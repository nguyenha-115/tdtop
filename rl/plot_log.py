import argparse
import re
import sys
from pathlib import Path

import matplotlib

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

RL_DIR = Path(__file__).resolve().parent
LINE = re.compile(r"\[N(?P<stage>\d+)\]\s+it\s+(?P<it>\d+)/(?P<n_it>\d+)\s+G=(?P<G>-?[\d.]+(?:e-?\d+)?)"
                  r".*?ent=(?P<ent>-?[\d.]+(?:e-?\d+)?).*?infeasible=(?P<infeasible>[\d.]+)")

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
PANELS = [("G", "G / return (trung bình quỹ đạo khả thi)", "#2a78d6"),
          ("infeasible", "infeasible (tỉ lệ quỹ đạo hỏng)", "#eb6834"),
          ("ent", "ent (entropy) - giảm từ từ", "#1baf7a")]


def read_text(path):
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def parse(path):
    rows = []
    if Path(path).suffix.lower() == ".csv":
        import csv
        recs = list(csv.DictReader(read_text(path).splitlines()))
        n_it = max(int(r["it"]) for r in recs) if recs else 0
        return [(0, int(r["it"]), n_it, float(r["ret"]), float(r["infeasible"]), float(r["ent"])) for r in recs]
    for ln in read_text(path).splitlines():
        m = LINE.search(ln)
        if m:
            rows.append((int(m["stage"]), int(m["it"]), int(m["n_it"]), float(m["G"]),
                         float(m["infeasible"]), float(m["ent"])))
    return rows


def smooth(y, w):
    y = np.asarray(y, dtype=float)
    if w <= 1 or len(y) < 2:
        return y
    k = np.ones(w)
    return np.convolve(y, k, "same") / np.convolve(np.ones_like(y), k, "same")


def plot_full(path, out, window, plt):
    """6 ô: val_HV, val_UT, phần thưởng, entropy, KL, mất mát critic (cần train_log.csv của ppo/train.py)."""
    import csv
    recs = list(csv.DictReader(read_text(path).splitlines()))
    if len(recs) < 2:
        raise SystemExit(f"{path}: chưa đủ dòng log (cần >= 2)")

    def col(key):
        v = [(int(r["it"]), float(r[key])) for r in recs if r.get(key)]
        return np.array([a for a, _ in v]), np.array([b for _, b in v])

    blue, n_it = "#2a78d6", int(recs[-1]["it"])
    fig, axes = plt.subplots(3, 2, figsize=(12, 10.3), facecolor=SURFACE)
    rx, ry = col("val_rep")
    rep_it = rx[ry.argmax()] if len(rx) else None              # vòng được lưu làm best_rep.pt
    for ax, key, title in zip(axes[0], ("val_hv", "val_ut"),
                              ("val_HV (giải mã tham lam)", "val_UT (expected utility)")):
        x, y = col(key)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        if not len(x):
            continue
        ax.plot(x, y, "-o", color=blue, lw=2, ms=4)
        i = int(y.argmax())
        txt = f"cao nhất {y[i]:.4f} (vòng {x[i]})" + ("\n= best.pt" if key == "val_hv" else "")
        ax.plot(x[i], y[i], "o", ms=12, mfc="none", mec=INK, mew=1.5)
        ax.annotate(txt, (x[i], y[i]), xytext=(0, -20), textcoords="offset points", ha="center", va="top",
                    fontsize=9.5, color=INK)
        if key == "val_hv" and rep_it is not None and rep_it in x:
            j = int(np.where(x == rep_it)[0][0])
            ax.plot(x[j], y[j], "s", ms=11, mfc="none", mec="#eb6834", mew=1.5)
            ax.annotate(f"best_rep.pt\n{y[j]:.4f} (vòng {rep_it})", (x[j], y[j]), xytext=(0, -58),
                        textcoords="offset points", ha="center", va="top", fontsize=9.5, color=INK,
                        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8, "shrinkB": 7})
        ax.annotate(f"{y[-1]:.4f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=INK)
        ax.set_xlabel(f"vòng (đánh giá mỗi {x[1] - x[0]} vòng)" if len(x) > 1 else "vòng", color=INK2)
    for ax, key, title in zip(axes[1:].flat, ("ret", "ent", "kl", "vloss"),
                              ("Phần thưởng trung bình khi thu thập", "Entropy chính sách",
                               "KL xấp xỉ (π_old ‖ π)", "Mất mát của critic")):
        x, y = col(key)
        ys = smooth(y, window)
        ax.plot(x, y, color=blue, alpha=0.28, lw=0.8)
        ax.plot(x, ys, color=blue, lw=2)
        ax.annotate(f"{ys[-1]:.3g}", (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=INK)
        if key in ("kl", "vloss"):
            ax.set_ylim(0, max(np.quantile(y, 0.995), ys.max()) * 1.03)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.set_xlabel("vòng", color=INK2)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, n_it * 1.09)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(colors=INK2, length=0, labelsize=9)
    fig.text(0.015, 0.975, f"Log huấn luyện PPO – {path.parent.name}", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.015, 0.952, f"{n_it} vòng, {float(recs[-1]['t']) / 3600:.1f} giờ; bốn ô dưới: mờ = từng vòng, "
             f"đậm = trung bình trượt {window} vòng; KL và critic cắt 0,5% giá trị cao nhất", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=1.5, w_pad=2.5)
    out = Path(out) if out else path.with_name("train_full.png")
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"đã lưu {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=str(RL_DIR / "outputs" / "ppo" / "checkpoints" / "train_log.csv"))
    ap.add_argument("--out", default=None, help="file ảnh (mặc định: cùng thư mục, đuôi .png)")
    ap.add_argument("--window", type=int, default=5, help="cửa sổ làm mượt (số điểm log)")
    ap.add_argument("--full", action="store_true", help="vẽ 6 ô -> train_full.png (chỉ với train_log.csv)")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(a.log)
    if not path.exists():
        raise SystemExit(f"không thấy {path}. Tạo log bằng: python ppo/train.py ... 2>&1 | tee outputs/logs/train.log")
    if a.full:
        plot_full(path, a.out, a.window, plt)
        if a.show:
            plt.show()
        return
    rows = parse(path)
    if len(rows) < 2:
        raise SystemExit(f"{path}: chưa đủ dòng log dạng '[N..] it ../..  G=...' (cần >= 2)")

    x, off, stage_start, prev = [], 0, [], None
    for st, it, n_it, *_ in rows:
        if prev is not None and st != prev:
            off += last_n
            stage_start.append(off)
        prev, last_n = st, n_it
        x.append(off + it)
    x = np.array(x)
    data = {k: np.array([r[i] for r in rows]) for k, i in (("G", 3), ("infeasible", 4), ("ent", 5))}

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, facecolor=SURFACE)
    for ax, (key, title, color) in zip(axes, PANELS):
        y, ys = data[key], smooth(data[key], a.window)
        ax.set_facecolor(SURFACE)
        ax.plot(x, y, color=color, alpha=0.28, lw=1)
        ax.plot(x, ys, color=color, lw=2, solid_capstyle="round")
        ax.plot(x[-1], ys[-1], "o", ms=8, color=color, mec=SURFACE, mew=2)
        ax.annotate(f"{ys[-1]:.3g}", (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10, color=INK)
        for s in stage_start:
            ax.axvline(s, color=INK2, lw=0.8, ls=":")
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK2, length=0, labelsize=9)
        ax.margins(x=0.02)
    axes[1].set_ylim(bottom=min(0.0, data["infeasible"].min()))
    axes[-1].set_xlabel("vòng huấn luyện" + (" (đường chấm dọc = đổi giai đoạn)" if stage_start else ""),
                        color=INK2, fontsize=10)
    fig.suptitle(f"{path.name}  -  mờ: giá trị log, đậm: trung bình trượt {a.window} điểm", x=0.01, ha="left",
                 fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0, 0.96, 0.97))
    out = Path(a.out) if a.out else path.with_suffix(".png")
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"đã lưu {out}")


if __name__ == "__main__":
    main()
