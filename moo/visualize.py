"""Trực quan hóa kết quả các thuật toán đa mục tiêu (moo_algorithm) cho bài toán TD-TOP (xe tải + UAV).

Đọc kết quả  : moo/result/<algo>/<subfolder>/<instance>.json   (do utils.py ghi: build_result)
Đọc dữ liệu  : data/data/<subfolder>/<instance>.json            (tổng giá trị Σp, nếu có)
Ghi ảnh      : moo/img/<algo>/<subfolder>/<instance>_<loại>.png  (nhiều --algo -> moo/img/compare/...)

Các loại hình (--plot):
    pareto : mặt Pareto f2 (năng lượng UAV, Wh, ↓) - f1 (giá trị thông tin, ↑), đánh dấu nghiệm tiêu biểu.
    hv     : hội tụ hypervolume của kho Pareto + kích thước mặt Pareto (trục x: --x gen | evals | time).

Nghiệm đánh dấu trên mặt Pareto (--solution, có thể nhiều; chỉ khi vẽ 1 thuật toán):
    knee   : điểm "khuỷu" của mặt Pareto (bỏ qua nghiệm rỗng)
    max_f1 : giá trị thông tin lớn nhất (năng lượng nhỏ nhất khi hòa)
    min_f2 : năng lượng nhỏ nhất trong các nghiệm có phục vụ (f1 > 0)
    <số i> : nghiệm thứ i khi sắp mặt Pareto theo f2 tăng (0 = năng lượng nhỏ nhất; -1 = lớn nhất)

Ghi chú: nghiệm f1 = 0, f2 = 0 (không bay UAV) là đầu mút hợp lệ của mặt Pareto; --drop-empty để bỏ khỏi hình.

Cách chạy:
    python visualize.py --filename S042_N10_C_R3.json --subfolder S/N10
    python visualize.py --filename S042_N10_C_R3.json                       # tự tìm subfolder
    python visualize.py --subfolder S/N10 --plot pareto
    python visualize.py --filename S042_N10_C_R3.json --solution knee max_f1 3
    python visualize.py --filename S042_N10_C_R3.json --algo nsga2 moead --x evals   # so sánh pareto + hv
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from config import DATA_ROOT, EPS, MOO_ROOT, RESULT_ROOT  # noqa: E402

IMG_ROOT = MOO_ROOT / "img"
PLOTS = ["pareto", "hv"]
X_AXES = {"gen": ("Thế hệ (generation)", None),
          "evals": ("Số lần đánh giá (evaluations)", "evaluations"),
          "time": ("Thời gian (s)", "time")}

# ----------------------------------------------------------------- style (cùng bảng màu với compare.py)
COLORS = ["#FF1F5B", "#009ADE", "#00CD6C", "#FFC61E", "#AF58BA", "#F28522",
          "#00B8B8", "#E5007E", "#7A5CFF", "#A0B700", "#6E4B3A"]
ALGO_COLOR = {"nsga2": "#FF1F5B", "moead": "#009ADE", "mode": "#00CD6C", "nsga3": "#F28522",
              "mopso": "#AF58BA", "pfgmoea": "#00B8B8"}
INK, MUTED = "#222233", "#8A8A9A"
# nghiệm tiêu biểu: (màu, nhãn, marker)
MARKERS = {"knee": ("#E5007E", "Knee", "*"), "max_f1": ("#00A65A", "max f1", "D"),
           "min_f2": ("#7A5CFF", "min f2", "s")}
PARETO_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]   # marker mặt Pareto khi so sánh nhiều thuật toán
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#FAFAFC", "axes.edgecolor": "#BBBBC8",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12.5, "axes.titlepad": 10, "axes.labelsize": 10.5, "axes.labelcolor": INK,
    "xtick.color": "#555566", "ytick.color": "#555566",
    "grid.color": "#D9D9E3", "grid.linestyle": "--", "grid.linewidth": 0.7,
    "legend.frameon": True, "legend.framealpha": 0.93, "legend.edgecolor": "#DDDDDD", "legend.fontsize": 8.5,
})


def algo_colors(algos):
    """{algo: màu} cố định cho từng thuật toán (cùng màu ở mọi hình)."""
    spare = [c for c in COLORS if c not in ALGO_COLOR.values()] or COLORS
    out, k = {}, 0
    for a in algos:
        if a.lower() in ALGO_COLOR:
            out[a] = ALGO_COLOR[a.lower()]
        else:
            out[a] = spare[k % len(spare)]
            k += 1
    return out


def subtitle(ax, text):
    """Dòng chú thích nhỏ ngay dưới tiêu đề."""
    ax.text(0.5, 1.005, text, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=MUTED)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Vẽ kết quả thuật toán đa mục tiêu (TD-TOP)")
    p.add_argument("--filename", type=str, help="Tên file JSON instance, vd S042_N10_R_R3.json")
    p.add_argument("--subfolder", type=str, help="Thư mục con, vd S/N10")
    p.add_argument("--algo", type=str, nargs="+", default=["nsga2"],
                   help="Thư mục kết quả trong result-root (nhiều -> so sánh). Default: nsga2")
    p.add_argument("--plot", type=str, nargs="+", default=PLOTS, choices=PLOTS,
                   help="Loại hình cần vẽ. Default: pareto hv")
    p.add_argument("--solution", type=str, nargs="+", default=["knee", "max_f1"],
                   help="Nghiệm đánh dấu: knee | max_f1 | min_f2 | chỉ số theo f2 tăng")
    p.add_argument("--x", type=str, default="gen", choices=list(X_AXES), help="Trục x của hình hv")
    p.add_argument("--drop-empty", "--drop_empty", action="store_true",
                   help="Bỏ nghiệm f1 = 0 (không phục vụ nút nào) khỏi hình")
    p.add_argument("--result-root", "--result_root", type=str, default=str(RESULT_ROOT))
    p.add_argument("--data-root", "--data_root", type=str, default=str(DATA_ROOT))
    p.add_argument("--img-root", "--img_root", type=str, default=str(IMG_ROOT))
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args(argv)


# ====================================================================
# Đọc file
# ====================================================================
def collect(args):
    """Danh sách (filename, subfolder) cần vẽ, tìm trong kết quả của thuật toán đầu tiên."""
    base = Path(args.result_root) / args.algo[0]
    if args.filename and args.subfolder:
        return [(args.filename, args.subfolder)]
    if args.filename:
        matches = sorted(base.glob(f"**/{args.filename}"))
        if not matches:
            sys.exit(f"Không tìm thấy {args.filename} trong {base}")
        return [(m.name, m.parent.relative_to(base).as_posix()) for m in matches]
    if args.subfolder:
        folder = base / args.subfolder
        if not folder.is_dir():
            sys.exit(f"Không có thư mục kết quả: {folder}")
        return [(f.name, args.subfolder) for f in sorted(folder.glob("*.json"))]
    sys.exit("Cần truyền --filename và/hoặc --subfolder")


def load_json(path: Path):
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def total_profit(args, subfolder, filename):
    """Σp của instance (None nếu không có file dữ liệu)."""
    data = load_json(Path(args.data_root) / subfolder / filename)
    return None if data is None else sum(nd["p"] for nd in data["InfoNodes"])


def out_path(args, algo_dir, subfolder, name, suffix) -> Path:
    p = Path(args.img_root) / algo_dir / subfolder / f"{name}_{suffix}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ Saved {path}")


# ====================================================================
# Mặt Pareto & chọn nghiệm
# ====================================================================
def front_of(result, drop_empty=False):
    """Nghiệm khả thi trên mặt Pareto, sắp theo f2 tăng (f1 giảm khi hòa)."""
    front = [e for e in result.get("pareto_front", []) if e.get("violation_h", 0) <= EPS]
    if drop_empty:
        front = [e for e in front if e["f1_total_value"] > 0]
    return sorted(front, key=lambda e: (e["f2_total_energy_wh"], -e["f1_total_value"]))


def xy(front):
    return np.array([[e["f2_total_energy_wh"], e["f1_total_value"]] for e in front], dtype=float).reshape(-1, 2)


def knee_index(front):
    """Điểm khuỷu: nằm phía trên (f1 cao so với f2) và xa nhất đoạn nối hai đầu mút (không gian chuẩn hóa),
    bỏ qua nghiệm rỗng."""
    idx = [i for i, e in enumerate(front) if e["f1_total_value"] > 0] or list(range(len(front)))
    if len(idx) < 3:
        return idx[-1]
    pts = xy([front[i] for i in idx])
    norm = (pts - pts.min(0)) / np.maximum(np.ptp(pts, 0), 1e-12)
    a, b = norm[0], norm[-1]
    u, v = b - a, norm - a
    d = (u[0] * v[:, 1] - u[1] * v[:, 0]) / max(np.linalg.norm(u), 1e-12)   # > 0: phía trên dây cung
    return idx[int(np.argmax(d))]


def pick_solutions(front, wanted):
    """[(nhãn, chỉ số trong front)] theo --solution, bỏ trùng."""
    if not front:
        return []
    out, seen = [], set()
    served = [i for i, e in enumerate(front) if e["f1_total_value"] > 0]
    for s in wanted:
        if s == "knee":
            i = knee_index(front)
        elif s == "max_f1":
            i = max(range(len(front)), key=lambda j: (front[j]["f1_total_value"], -front[j]["f2_total_energy_wh"]))
        elif s == "min_f2":
            i = served[0] if served else 0
        else:
            try:
                i = int(s)
            except ValueError:
                print(f"  --solution '{s}' không hợp lệ, bỏ qua")
                continue
            if not -len(front) <= i < len(front):
                print(f"  --solution {i} ngoài phạm vi (mặt Pareto có {len(front)} nghiệm), bỏ qua")
                continue
            i %= len(front)
            s = f"sol{i}"
        if i not in seen:
            seen.add(i)
            out.append((s, i))
    return out


# ====================================================================
# 1. Mặt Pareto
# ====================================================================
def plot_pareto(args, results, sum_p, filename, subfolder, algo_dir):
    name = Path(filename).stem
    single = len(results) == 1
    colors = algo_colors(results)
    fig, ax = plt.subplots(figsize=(10, 6.2))

    f1_ref, fronts = None, {}
    for algo, res in results.items():
        f1_ref = f1_ref or (res.get("hv_reference") or {}).get("f1_norm")
        front = front_of(res, args.drop_empty)
        if front:
            fronts[algo] = front
    x_hi = max((xy(f)[:, 0].max() for f in fronts.values()), default=1.0)

    y_hi = max([xy(f)[:, 1].max() for f in fronts.values()] + [sum_p or 0, f1_ref or 0, 1])
    n = len(fronts)
    for k_algo, (algo, front) in enumerate(fronts.items()):
        res, c, pts = results[algo], colors[algo], xy(front)
        # bậc thang của mặt Pareto (vùng trội) kéo dài tới mép phải
        sx, sy = np.append(pts[:, 0], x_hi * 1.04), np.append(pts[:, 1], pts[-1, 1])
        if single:
            ax.fill_between(sx, sy, 0, step="post", color=c, alpha=0.10, lw=0)
        ax.step(sx, sy, where="post", color=c, lw=2 if single else 1.6, alpha=0.85, zorder=2 + k_algo / n)
        # nhiều thuật toán: marker khác nhau, vẽ trước to hơn để điểm trùng nhau vẫn thấy
        mk = "o" if single else PARETO_MARKERS[k_algo % len(PARETO_MARKERS)]
        size = 46 if single else 110 - 70 * k_algo / max(n - 1, 1)
        ax.scatter(pts[:, 0], pts[:, 1], s=size, marker=mk, color=c, edgecolors="white", linewidths=1.1,
                   zorder=3 + k_algo / n,
                   label=f"{algo.upper()}:  {len(front)} nghiệm · HV = {res.get('hypervolume', 0):.4f} · "
                         f"{res.get('evaluations', 0)} eval · {res.get('time', 0):.1f}s")
        if single:
            for k, (lab, i) in enumerate(pick_solutions(front, args.solution)):
                col, txt, mk = MARKERS.get(lab, ("#F28522", lab, "o"))
                e = front[i]
                px, py = e["f2_total_energy_wh"], e["f1_total_value"]
                ax.scatter([px], [py], s=260 if mk == "*" else 120, marker=mk, color=col, edgecolors="white",
                           linewidths=1.3, zorder=5)
                right = px < 0.6 * x_hi           # nhãn bên phải điểm nếu điểm nằm bên trái hình
                up = py < 0.45 * y_hi             # nhãn phía trên điểm nếu điểm nằm thấp
                ax.annotate(f"{txt}\n{px:.1f} Wh · f1 = {py:.0f}", (px, py), textcoords="offset points",
                            xytext=(22 if right else -22, (24 if up else -36) + (12 if up else -12) * k),
                            ha="left" if right else "right", va="bottom" if up else "top",
                            fontsize=8.5, color=col, fontweight="bold", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1, alpha=0.95),
                            arrowprops=dict(arrowstyle="-", color=col, lw=1))

    def ref_line(y, label, ls):
        ax.axhline(y, color=MUTED, ls=ls, lw=1, zorder=1)
        ax.annotate(label, (0, y), xycoords=("axes fraction", "data"), xytext=(4, 3), textcoords="offset points",
                    fontsize=8.5, color=MUTED, va="bottom")

    if sum_p is not None:
        ref_line(sum_p, f"Σp = {sum_p}", ":")
    if f1_ref is not None and (sum_p is None or f1_ref < sum_p - 1e-9):   # có nút UAV không với tới được
        ref_line(f1_ref, f"Σp với tới được = {f1_ref:.0f}", "--")
    ax.set_xlim(left=min(0, ax.get_xlim()[0]), right=x_hi * 1.04)
    ax.set_ylim(0, y_hi * 1.06)
    ax.set_xlabel("f2 - Tổng năng lượng UAV (Wh)  ↓")
    ax.set_ylabel("f1 - Tổng giá trị thông tin  ↑")
    ax.set_title(f"Mặt Pareto - {name}", pad=20)
    subtitle(ax, subfolder + ("" if single else f" · so sánh {len(fronts)} thuật toán"))
    ax.grid(True)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, out_path(args, algo_dir, subfolder, name, "pareto"), args.dpi)


# ====================================================================
# 2. Hội tụ hypervolume
# ====================================================================
def history_series(res, x_axis):
    """(x, hv, front_size) theo thế hệ từ res['history']."""
    hist = res.get("history", {})
    keys = sorted(hist, key=int)
    if not keys:
        return None
    field = X_AXES[x_axis][1]
    x = np.array([int(k) if field is None else hist[k].get(field, np.nan) for k in keys], dtype=float)
    hv = np.array([hist[k]["hypervolume"] for k in keys], dtype=float)
    fs = np.array([hist[k]["front_size"] for k in keys], dtype=float)
    return x, hv, fs


def plot_hv(args, results, filename, subfolder, algo_dir):
    name = Path(filename).stem
    xlabel = X_AXES[args.x][0]
    single = len(results) == 1
    colors = algo_colors(results)
    if single:   # trên: HV, dưới: kích thước mặt Pareto (chung trục x)
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.15], "hspace": 0.08})
    else:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})

    sub = subfolder
    for algo, res in results.items():
        s = history_series(res, args.x)
        if s is None:
            continue
        x, hv, fs = s
        c = colors[algo]
        if single:
            ax2.fill_between(x, fs, 0, step="post", color="#7A5CFF", alpha=0.15, lw=0)
            ax2.step(x, fs, where="post", color="#7A5CFF", lw=1.6,
                     label=f"Kích thước mặt Pareto (cuối = {int(fs[-1])})")
            ax.fill_between(x, hv, hv.min(), color=c, alpha=0.12, lw=0)
            if res.get("stop_reason"):
                sub += f" · dừng: {res['stop_reason']}"
        else:
            ax2.step(x, fs, where="post", color=c, lw=1.8, label=f"{algo.upper()} (cuối = {int(fs[-1])})")
        ax.plot(x, hv, color=c, lw=2.5, label=f"{algo.upper()} HV (cuối = {hv[-1]:.5f})")
        ax.scatter([x[-1]], [hv[-1]], s=55, color=c, edgecolors="white", linewidths=1.3, zorder=5)

    ax.set_ylabel("Hypervolume (o1 = 1 - f1/F1_REF, o2 = f2/F2_REF)")
    ax.set_title(f"Hội tụ hypervolume - {name}", pad=20)
    subtitle(ax, sub)
    ax.grid(True)
    ax.legend(loc="lower right")
    ax2.set_ylabel("Số nghiệm\nmặt Pareto" if single else "Số nghiệm trên mặt Pareto")
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel(xlabel)
    ax2.grid(True)
    if single:
        ax.set_xlabel("")
        ax2.set_ylim(top=ax2.get_ylim()[1] * 1.15)
        ax2.legend(loc="lower right")
    else:
        ax.set_xlabel(xlabel)
        ax2.set_title(f"Kích thước mặt Pareto - {name}", pad=20)
        subtitle(ax2, subfolder)
        ax2.legend(loc="lower right")
    if not single:
        fig.tight_layout()
    save(fig, out_path(args, algo_dir, subfolder, name, "hv" if args.x == "gen" else f"hv_{args.x}"), args.dpi)


# ====================================================================
def run(args, filename, subfolder):
    results = {}
    for algo in args.algo:
        res = load_json(Path(args.result_root) / algo / subfolder / filename)
        if res is None:
            print(f"  Không có kết quả {algo}/{subfolder}/{filename}")
            continue
        results[algo] = res
    if not results:
        return
    algo_dir = args.algo[0] if len(results) == 1 else "compare"
    if "pareto" in args.plot:
        plot_pareto(args, results, total_profit(args, subfolder, filename), filename, subfolder, algo_dir)
    if "hv" in args.plot:
        plot_hv(args, results, filename, subfolder, algo_dir)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    for fname, sfolder in collect(args):
        try:
            run(args, fname, sfolder)
        except Exception as e:  # file lỗi thì bỏ qua, chạy tiếp
            print(f"Bỏ qua {sfolder}/{fname}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
