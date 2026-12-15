"""So sánh phương pháp đề xuất (PPO + NSGA-II, O1-O6) với các thuật toán trong moo/result trên bộ test.

    python rl/plot_compare_moo.py                          # rl/outputs/compare/ppoA2_lns với 6 thuật toán moo
    python rl/plot_compare_moo.py --cfg ppoA2_o15 --name "PPO+NSGA-II (O1-O5)"

Ra rl/outputs/figs/<prefix>_{hv_gen,hv_final,pareto}.png (--time, --init: thêm hình theo thời gian / giai đoạn khởi tạo). HV: o1 = 1 - f1/F1_REF, o2 = f2/F2_REF, ref (1, 1).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUBS = ["S/N10", "S/N20", "S/N30", "L/N100", "L/N200"]
MOO = {"pfgmoea": "PFG-MOEA", "nsga2": "NSGA-II", "nsga3": "NSGA-III", "mode": "MODE", "moead": "MOEA/D", "mopso": "MOPSO"}
OURS = ("ours", "ours2")                     # phương pháp đề xuất: --cfg và (tùy chọn) --cfg2
COLOR = {"ours": "#257de0", "ours2": "#191919", "pfgmoea": "#f47230", "nsga2": "#00b894", "nsga3": "#f2a600", "mode": "#ee7fac",
         "moead": "#008a17", "mopso": "#6a4ce2"}
MARK = {"ours": "o", "ours2": "d", "pfgmoea": "s", "nsga2": "^", "nsga3": "v", "mode": "D", "moead": "P", "mopso": "X"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PARETO = [("S/N30", "S042_N30_RC_R3.json"), ("L/N100", "L042_N100_RC_R3.json"), ("L/N200", "L042_N200_RC_R3.json")]


def load(path):
    """-> dict(gen, t, hv, final, front [(f1, f2)]) cho cả định dạng rl và moo."""
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if "hv" in d:
        h = sorted(d["history"], key=lambda r: r["gen"])
        return dict(gen=[r["gen"] for r in h], t=[r["t"] for r in h], hv=[r["hv"] for r in h], final=d["hv"],
                    front=[(p["f1"], p["f2"]) for p in d["front"]])
    h = d["history"]
    ks = sorted(h, key=int)
    return dict(gen=[int(k) for k in ks], t=[h[k]["time"] for k in ks], hv=[h[k]["hypervolume"] for k in ks],
                final=d["hypervolume"], front=[(p["f1_total_value"], p["f2_total_energy_wh"]) for p in d["pareto_front"]
                                               if p["violation_h"] <= 1e-9 and not p["verify_errors"]])


def mean_curve(runs, key):
    """HV trung bình theo lưới x chung, chỉ từ khi MỌI instance đã có điểm đầu; instance đã dừng giữ HV cuối."""
    lo, hi = max(r[key][0] for r in runs), max(r[key][-1] for r in runs)
    x = np.arange(lo, hi + 1) if key == "gen" else np.geomspace(max(lo, 1e-2), hi, 300)
    y = [np.asarray(r["hv"])[np.clip(np.searchsorted(r[key], x, side="right") - 1, 0, None)] for r in runs]
    return x, np.mean(y, 0)


def init_trace(cfg, sub, name, seed, n_perm=20):
    """Giai đoạn khởi tạo (trước thế hệ 0) của phương pháp đề xuất: tái tạo đúng quần thể đầu như rl/ppo/nsga2 (cùng
    checkpoint, seed), rồi tính HV khi nghiệm được thêm dần: nghiệm PPO trước, nghiệm heuristic sau. PPO giải mã cả lô
    cùng lúc nên không có thứ tự tự nhiên -> lấy trung bình n_perm thứ tự ngẫu nhiên trong mỗi nhóm.
    -> (HV theo tỉ lệ nghiệm PPO, HV theo tỉ lệ nghiệm heuristic, HV thế hệ 0), mỗi phần 51 mốc."""
    import torch
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from rl.ppo import operators as ops
    from rl.ppo.common import DATA_ROOT, Instance, das_dennis, set_seed
    from rl.ppo.model import PPONet
    from rl.ppo.nsga2 import init_population
    from rl.ppo.sol import hv2d
    with open(ROOT / "rl/outputs/compare" / cfg / sub / name, encoding="utf-8") as fh:
        ckpt = json.load(fh)["ckpt"]
    if not Path(ckpt).exists():                            # kết quả cũ ghi đường dẫn runs2/A_base (nay là checkpoints/)
        ckpt = ROOT / "rl/outputs/ppo/checkpoints/best.pt"
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    set_seed(seed)
    inst, Lam = Instance(DATA_ROOT / sub / name), das_dennis(100)
    net, _ = PPONet.load(ckpt)
    net.eval()
    ctx = ops.Ctx(inst, net, np.random.default_rng(seed), Lam, 8, "weighted")
    ppo = np.array([x.obj for x in init_population(ctx, 100, Lam)])
    heu = np.array([x.obj for x in ops.heuristic_init(ctx, 100) if x.feasible]).reshape(-1, 2)
    if n_perm == 0:                                        # chỉ cần HV của riêng nhóm heuristic và của cả hai nhóm
        return hv2d(heu), hv2d(np.vstack([ppo, heu]))
    rng, fr = np.random.default_rng(0), np.linspace(0, 1, 51)
    A = np.zeros((2, n_perm, len(fr)))
    for i in range(n_perm):
        p, h = ppo[rng.permutation(len(ppo))], heu[rng.permutation(len(heu))]
        A[0, i] = [hv2d(p[:int(round(f * len(p)))]) for f in fr]
        A[1, i] = [hv2d(np.vstack([p, h[:int(round(f * len(h)))]])) for f in fr]
    return A[0].mean(0).tolist(), A[1].mean(0).tolist(), hv2d(np.vstack([ppo, heu]))


def split_init(runs, cfg, seed):
    """Tách khởi tạo của phương pháp đề xuất thành hai bước: thế hệ 0 = nghiệm heuristic, thế hệ 1 = thêm lô ~100 nghiệm
    PPO (= thế hệ 0 cũ), các thế hệ sau lùi một bước. Cắt ở đúng số thế hệ cũ -> HV cuối = HV thế hệ áp chót của lần chạy."""
    for sub in SUBS:
        old, new, g0, bad = [], [], [], 0
        for f, r in runs[sub].items():
            h, both = init_trace(cfg, sub, f, seed, n_perm=0)
            bad += abs(both - r["hv"][0]) > 1e-6
            old.append(r["final"])
            g0.append((h, r["hv"][0]))
            r["hv"] = [h] + r["hv"][:-1]
            r["final"] = r["hv"][-1]
            new.append(r["final"])
        d = np.array(new) - np.array(old)
        print(f"{sub}: thế hệ 0 {np.mean(g0, 0)[0]:.4f} -> thế hệ 1 {np.mean(g0, 0)[1]:.4f} | HV cuối {np.mean(old):.6f} -> "
              f"{np.mean(new):.6f} (TB {d.mean():+.1e}, lớn nhất {d.min():+.1e}, đổi ở {(d != 0).sum()}/{len(d)}) | "
              f"tái tạo lệch {bad}/{len(d)}")


def curves_init(D, names, cfg, seed, title, sub, out):
    """Như curves(gen), thêm vùng khởi tạo [-20, 0]: [-20, -10] nghiệm PPO, [-10, 0] nghiệm heuristic."""
    cache = out.with_name(f"init_{cfg}_s{seed}.json")
    tr = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for ax, s in zip(axs.flat, SUBS):
        bad = 0
        for f, r in D["ours"][s].items():
            if f"{s}/{f}" not in tr:
                tr[f"{s}/{f}"] = init_trace(cfg, s, f, seed)
            bad += abs(tr[f"{s}/{f}"][2] - r["hv"][0]) > 1e-6
        cache.write_text(json.dumps(tr), encoding="utf-8")
        P, H = (np.mean([tr[f"{s}/{f}"][i] for f in D["ours"][s]], 0) for i in (0, 1))
        print(f"{s}: khởi tạo lệch HV thế hệ 0 đã lưu ở {bad}/{len(D['ours'][s])} instance | "
              f"PPO 10/50/100% = {P[5]:.4f} {P[25]:.4f} {P[-1]:.4f} | +heuristic = {H[-1]:.4f}")
        ax.axvspan(-20, -10, color=COLOR["ours"], alpha=0.10, lw=0)
        ax.axvspan(-10, 0, color="#9a9a9a", alpha=0.14, lw=0)
        ends, starts = [], []
        for a in reversed(list(names)):
            x, y = mean_curve(list(D[a][s].values()), "gen")
            ax.plot(x, y, color=COLOR[a], lw=3 if a in OURS else 1.8,
                    ls="--" if a == "ours2" else "-", zorder=5 if a in OURS else 3)
            ax.plot(x[-1], y[-1], MARK[a], color=COLOR[a], ms=8, mec="white", mew=1.2, zorder=6)
            ends.append(y[-1])
            starts.append(y[0])
        ax.plot(np.linspace(-20, -10, 51), P, color=COLOR["ours"], lw=3, ls=(0, (1.5, 0.8)), zorder=5)
        ax.plot(np.linspace(-10, 0, 51), H, color=COLOR["ours"], lw=3, ls=(0, (1.5, 0.8)), zorder=5)
        lo = min(min(starts), P[10])                        # P[10]: 20% số nghiệm PPO
        ax.set_ylim(lo - 0.03 * (max(ends) - lo), max(ends) + 0.12 * (max(ends) - lo))
        for x, t in ((-15, "PPO"), (-5, "heur.")):
            ax.text(x, 0.985, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=INK2)
        ax.set_xlim(-21, 104)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        style(ax, s, "khởi tạo  |  thế hệ", "HV trung bình")
    ax = axs.flat[-1]
    ax.axis("off")
    hs = [plt.Line2D([], [], color=COLOR["ours"], lw=3, ls=(0, (1.5, 0.8)))]
    hs += [plt.Line2D([], [], color=COLOR[a], marker=MARK[a], ms=8, mec="white", lw=3 if a == "ours" else 1.8) for a in names]
    ax.legend(hs, ["Đề xuất – đang khởi tạo", *names.values()], loc="center", frameon=False, fontsize=12, labelspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    finish(fig, title, sub, out)


def style(ax, title, xl=None, yl=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.set_xlabel(xl or "", color=INK2)
    ax.set_ylabel(yl or "", color=INK2)


def finish(fig, title, sub, out):
    h = fig.get_figheight()                                # đặt theo inch để không chồng nhau ở hình thấp
    fig.text(0.012, 1 - 0.12 / h, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.012, 1 - 0.45 / h, sub, ha="left", va="top", fontsize=10, color=INK2)
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"đã lưu {out}")


def curves(D, names, key, title, sub, out):
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for ax, s in zip(axs.flat, SUBS):
        low, top = [], []
        for a in reversed(list(names)):
            x, y = mean_curve(list(D[a][s].values()), key)
            ax.plot(x, y, color=COLOR[a], lw=3 if a in OURS else 1.8,
                    ls="--" if a == "ours2" else "-", zorder=5 if a in OURS else 3)
            ax.plot(x[-1], y[-1], MARK[a], color=COLOR[a], ms=8, mec="white", mew=1.2, zorder=6)
            low.append(y[min(len(y) - 1, 5 if key == "gen" else 0)] if a not in OURS else y[0])
            top.append(y[-1])
        lo = np.median(low) if key == "gen" else np.percentile(low, 40)
        lo = min(lo, min(top) - 0.05 * (max(top) - min(top)))
        ax.set_ylim(lo, max(top) + 0.06 * (max(top) - lo))
        if key == "t":
            ax.set_xscale("log")
        style(ax, s, "thế hệ" if key == "gen" else "thời gian (giây, thang log)", "HV trung bình")
    ax = axs.flat[-1]
    ax.axis("off")
    ax.legend([plt.Line2D([], [], color=COLOR[a], marker=MARK[a], ms=8, mec="white", lw=3 if a in OURS else 1.8,
                          ls="--" if a == "ours2" else "-") for a in names], list(names.values()), loc="center", frameon=False, fontsize=12, labelspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    finish(fig, title, sub, out)


def final_dots(D, names, out, sub):
    fig, axs = plt.subplots(1, 5, figsize=(17, 5), sharey=True)
    order = list(names)[::-1]
    for ax, s in zip(axs, SUBS):
        m = {a: np.mean([r["final"] for r in D[a][s].values()]) for a in order}
        lo, hi = min(m.values()), max(m.values())
        for i, a in enumerate(order):
            ax.plot(m[a], i, MARK[a], ms=11 if a in OURS else 9, color=COLOR[a], mec="white", mew=1.2)
            right = m[a] < lo + 0.6 * (hi - lo)
            ax.annotate(f"{m[a]:.4f}", (m[a], i), xytext=(9 if right else -9, 0), textcoords="offset points",
                        va="center", ha="left" if right else "right", fontsize=10, color=INK,
                        fontweight="bold" if a in OURS else "normal")
        ax.set_xlim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_yticks(range(len(order)), [names[a] for a in order])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        style(ax, s, "HV")
        ax.tick_params(axis="y", labelsize=11, colors=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    finish(fig, "HV cuối trung bình theo cỡ bài toán", sub, out)


def pareto(D, names, out):
    fig, axs = plt.subplots(1, 3, figsize=(17, 6))
    for ax, (s, f) in zip(axs, PARETO):
        for a in reversed(list(names)):
            p = np.array(sorted(D[a][s][f]["front"]))
            ax.plot(p[:, 0], p[:, 1], MARK[a], ms=3.5, color=COLOR[a], alpha=0.85, zorder=5 if a in OURS else 3, mew=0)
        style(ax, f"{s} – {Path(f).stem}", "f1: tổng giá trị (lớn hơn = tốt)", "f2: năng lượng Wh (nhỏ hơn = tốt)")
    fig.legend([plt.Line2D([], [], color=COLOR[a], marker=MARK[a], ms=8, lw=0) for a in names], list(names.values()),
               loc="lower center", ncol=len(names), frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    finish(fig, "Mặt Pareto cuối trên ba instance", "Instance seed 42, phân bố RC của mỗi cỡ; càng gần góc dưới bên phải càng tốt", out)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="ppoA2_lns", help="thư mục trong rl/outputs/compare")
    ap.add_argument("--name", default="Đề xuất (PPO + NSGA-II, O1–O6)")
    ap.add_argument("--cfg2", default=None, help="cấu hình đề xuất thứ hai (tùy chọn)")
    ap.add_argument("--name2", default=None)
    ap.add_argument("--prefix", default="moo", help="tiền tố tên ảnh")
    ap.add_argument("--time", action="store_true", help="vẽ thêm hình hội tụ theo thời gian chạy")
    ap.add_argument("--out", default=str(ROOT / "rl" / "outputs" / "figs"))
    ap.add_argument("--ppo-gen1", action="store_true",
                    help="thế hệ 0 = nghiệm heuristic, thế hệ 1 = lô nghiệm PPO (không vẽ mặt Pareto)")
    ap.add_argument("--init", action="store_true", help="vẽ thêm moo_hv_gen_init.png: có giai đoạn khởi tạo PPO + heuristic")
    ap.add_argument("--seed", type=int, default=42, help="seed của lần chạy --cfg (để tái tạo quần thể đầu)")
    a = ap.parse_args()
    names = {"ours": a.name, **({"ours2": a.name2 or a.cfg2} if a.cfg2 else {}), **MOO}
    base = {"ours": ROOT / "rl/outputs/compare" / a.cfg, "ours2": ROOT / "rl/outputs/compare" / (a.cfg2 or ""),
            **{m: ROOT / "moo/result" / m for m in MOO}}
    D = {m: {s: {p.name: load(p) for p in sorted((base[m] / s).glob("*.json"))} for s in SUBS} for m in names}
    for s in SUBS:                                        # chỉ giữ instance mà mọi thuật toán đều có
        common = set.intersection(*[set(D[m][s]) for m in names])
        for m in names:
            D[m][s] = {k: v for k, v in D[m][s].items() if k in common}
    n = {s: len(D["ours"][s]) for s in SUBS}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sub = f"Trung bình {'/'.join(str(v) for v in sorted(set(n.values())))} instance test mỗi cỡ, pop 100, 100 thế hệ, seed 42"
    if a.ppo_gen1:
        split_init(D["ours"], a.cfg, a.seed)
        sub += "; đề xuất: thế hệ 0 = heuristic, thế hệ 1 = thêm ~100 nghiệm PPO"
    curves(D, names, "gen", "Hội tụ HV theo thế hệ", sub + "; trục y cắt bớt phần đầu", out / f"{a.prefix}_hv_gen.png")
    if a.init:
        curves_init(D, names, a.cfg, a.seed, "Hội tụ HV theo thế hệ, gồm cả giai đoạn khởi tạo",
                    sub + "; vùng tô màu: thêm dần ~100 nghiệm PPO rồi ~100 nghiệm heuristic (thứ tự ngẫu nhiên)",
                    out / f"{a.prefix}_hv_gen_init.png")
    if a.time:
        curves(D, names, "t", "Hội tụ HV theo thời gian chạy", sub + "; trục y cắt bớt phần đầu; dấu = lúc instance cuối cùng chạy xong",
               out / f"{a.prefix}_hv_time.png")
    final_dots(D, names, out / f"{a.prefix}_hv_final.png", sub + "; mỗi ô một thang HV riêng")
    if not a.ppo_gen1:                                     # file chỉ lưu mặt Pareto của thế hệ cuối gốc
        pareto(D, names, out / f"{a.prefix}_pareto.png")
    for m in names:
        d = [D["ours"][s][k]["final"] - D[m][s][k]["final"] for s in SUBS for k in D[m][s]]
        tie = []                                          # HV của đề xuất tại đúng thời gian chạy của thuật toán m
        for s in SUBS:
            e = [(max([h for h, t in zip(o["hv"], o["t"]) if t <= r["t"][-1]], default=np.nan), r["final"], o["t"][0] > r["t"][-1])
                 for k, r in D[m][s].items() for o in [D["ours"][s][k]]]
            ok = [x for x in e if not x[2]]
            tie.append(f"{s}: " + (f"{np.mean([x[0] - x[1] for x in ok]):+.4f} {sum(x[0] > x[1] + 1e-6 for x in ok)}/{len(ok)}" if ok else "-"))
        print(f"{names[m]:32} HV {np.mean([r['final'] for s in SUBS for r in D[m][s].values()]):.4f}  đề xuất thắng "
              f"{sum(x > 1e-6 for x in d)}/{len(d)} thua {sum(x < -1e-6 for x in d)} | t "
              + " ".join(f"{np.mean([r['t'][-1] for r in D[m][s].values()]):.0f}" for s in SUBS) + " | cùng thời gian: " + "; ".join(tie))


if __name__ == "__main__":
    main()
