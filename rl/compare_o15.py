"""So sánh phương pháp đề xuất PPOPS với các thuật toán moo: bảng HV theo phân bố + hình hội tụ HV.

Hai nguồn dữ liệu:
  * mặc định (1 seed): PPOPS = rl/outputs/compare/ppoA2_o15, moo = moo/result/<algo>
        python rl/compare_o15.py
  * --seeds-dir (nhiều seed, do rl/exp_seeds5.py tạo): <dir>/<phương pháp>/s<seed>/<sub>/<file>.json
        python rl/compare_o15.py --seeds-dir rl/outputs/seeds5

Chọn bộ dữ liệu:
    --subfolder L/N100 L/N200        nhóm cụ thể; "L" hoặc "S" 
    --dist C RC                      chỉ các phân bố này
    --filename L042_N100_C_R3        chỉ các instance này (một instance -> không lấy trung bình qua instance)
    --moo nsga2 pfgmoea              chỉ các thuật toán moo này (phương pháp đề xuất luôn có)
    --tag ten_rieng                  hậu tố tên file đầu ra

Đầu ra (rl/outputs/figs/ hoặc <seeds-dir>/figs/):
    compare_o15_hv_<tag>.png   : HV trung bình theo thế hệ, mỗi ô một kích thước
    compare_o15_dist_<tag>.csv : cùng số liệu dạng bảng dài
Dải màu / std:
  * nhiều seed: std giữa các seed (của HV trung bình qua các instance)
  * 1 seed: std trong cùng instance (Cousineau-Morey), bỏ mức HV riêng của từng instance
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from plot_hv import MOO_ROOT, OUT_ROOT, RL_ROOT, ROOT, moo_curve, rl_curve

DATA_ROOT = ROOT / "data" / "data"

PROPOSED_LABEL = "PPOPS (proposed)"
# phương pháp đề xuất PPOPS = PPO + NSGA-II, toán tử O1-O5 (rl/ppo/nsga2.py):
# seed 42 ở rl/outputs/compare/ppoA2_o15, nhiều seed ở <seeds-dir>/ppo_o15
PROPOSED_DIRS = {"ppoA2_o15", "ppo_o15"}
PROPOSED_SEED42 = "ppoA2_o15"
MOO_ORDER = ["nsga2", "nsga3", "moead", "mode", "mopso", "pfgmoea"]
MOO_LABEL = {"nsga2": "NSGA-II", "nsga3": "NSGA-III", "moead": "MOEA/D", "mode": "MODE",
             "mopso": "MOPSO", "pfgmoea": "PFG-MOEA"}
DISTS = ["C", "R", "RC"]


def dist_of(name: str) -> str:
    return name.split("_")[2]            # L042_N100_RC_R3.json -> RC


def methods_for(sub, moo_algos, seeds_dir=None):
    """[(nhãn, reader, [thư mục mỗi seed])]: các thuật toán moo rồi tới phương pháp đề xuất."""
    out = []
    if seeds_dir is None:
        for a in moo_algos:
            d = MOO_ROOT / a / sub
            if any(d.glob("*.json")):
                out.append((MOO_LABEL.get(a, a.upper()), moo_curve, [d]))
        d = RL_ROOT / PROPOSED_SEED42 / sub
        if any(d.glob("*.json")):
            out.append((PROPOSED_LABEL, rl_curve, [d]))
        return out
    found = {}
    for m in moo_algos + sorted(PROPOSED_DIRS):
        base = seeds_dir / m
        found[m] = {p.name: p / sub for p in sorted(base.glob("s*")) if any((p / sub).glob("*.json"))}
    found = {m: v for m, v in found.items() if v}
    if not found:
        return out
    # chỉ dùng các seed mà mọi phương pháp đều đủ instance (ghép theo tên seed, không theo thứ tự)
    full = max(len(list(d.glob("*.json"))) for v in found.values() for d in v.values())
    seeds = sorted(set.intersection(*[{s for s, d in v.items() if len(list(d.glob("*.json"))) == full}
                                      for v in found.values()]))
    if not seeds:
        return out
    for m, v in found.items():
        dirs = [v[s] for s in seeds]
        if m in PROPOSED_DIRS:
            out.append((PROPOSED_LABEL, rl_curve, dirs))
        else:
            out.append((MOO_LABEL.get(m, m.upper()), moo_curve, dirs))
    return out


def on_grid(x, y, grid):
    """Giá trị HV tại các thế hệ của lưới (giữ giá trị gần nhất trước đó; instance đã dừng giữ HV cuối)."""
    idx = np.clip(np.searchsorted(x, grid, side="right") - 1, 0, len(y) - 1)
    return y[idx]


def expand_subfolders(subs):
    """'L' -> ['L/N100', 'L/N200', ...] theo thư mục dữ liệu; nhóm đã chứa .json giữ nguyên. Sắp N10 < N20 < N100."""
    out = []
    for s in subs:
        s = s.strip("/\\").replace("\\", "/")
        base = DATA_ROOT / s
        if any(base.glob("*.json")) or not base.is_dir():
            found = [s]
        else:
            found = [p.parent.relative_to(DATA_ROOT).as_posix() for p in base.rglob("*.json")]
        key = lambda p: [int(t[1:]) if t[1:].isdigit() else t for t in p.split("/")]
        out += [p for p in sorted(set(found), key=key) if p not in out]
    return out


def keep_instance(name, dists=None, filenames=None):
    """Lọc instance theo phân bố (C / R / RC) và / hoặc tên file (có hoặc không có .json)."""
    if dists and dist_of(name) not in dists:
        return False
    if filenames and name not in filenames and Path(name).stem not in filenames:
        return False
    return True


def load_sub(sub, moo_algos, seeds_dir=None, dists=None, filenames=None):
    """-> (tên instance chung, {nhãn: {"curves": (S, n, G), "final": (S, n)}}).
    Chỉ lấy instance có ở mọi seed của mọi phương pháp (và qua bộ lọc dists / filenames)."""
    methods = methods_for(sub, moo_algos, seeds_dir)
    if not methods:
        return [], {}
    S = min(len(dirs) for _, _, dirs in methods)
    names = sorted(n for n in set.intersection(*[{f.name for f in d.glob("*.json")}
                                                 for _, _, dirs in methods for d in dirs[:S]])
                   if keep_instance(n, dists, filenames))
    if not names:
        return [], {}
    out = {}
    for label, reader, dirs in methods:
        runs = [[reader(d / n, "gen") for n in names] for d in dirs[:S]]
        G = int(max(x[-1] for r in runs for x, _, _ in r))
        grid = np.arange(G + 1, dtype=float)
        out[label] = {"curves": np.array([[on_grid(x, y, grid) for x, y, _ in r] for r in runs]),
                      "final": np.array([[f for _, _, f in r] for r in runs], dtype=float)}
    return names, out


def build_table(all_data):
    rows = []
    for sub, (names, data) in all_data.items():
        dist = np.array([dist_of(n) for n in names])
        for d in DISTS + ["All"]:
            mask = np.ones(len(names), bool) if d == "All" else dist == d
            if not mask.any():
                continue
            for label, v in data.items():
                F = v["final"][:, mask]                       # (S, n_d)
                if F.shape[0] > 1:                            # std giữa các seed của HV trung bình
                    per_seed = np.nanmean(F, axis=1)
                    mean, std = per_seed.mean(), per_seed.std()
                else:                                         # 1 seed: std giữa các instance
                    mean, std = np.nanmean(F), np.nanstd(F)
                rows.append({"size": sub, "dist": d, "method": label, "n": int(mask.sum()),
                             "seeds": F.shape[0], "mean": float(mean), "std": float(std)})
    return pd.DataFrame(rows)


def to_markdown(df):
    methods = list(dict.fromkeys(df["method"]))
    lines = ["| Kích thước | Phân bố | " + " | ".join(methods) + " |",
             "|---|---|" + "---|" * len(methods)]
    for (sub, d), g in df.groupby(["size", "dist"], sort=False):
        g = g.set_index("method")
        best = g["mean"].idxmax()
        cells = []
        for m in methods:
            if m not in g.index:
                cells.append("-")
                continue
            s = f"{g.at[m, 'mean']:.4f} ± {g.at[m, 'std']:.4f}"
            cells.append(f"**{s}**" if m == best else s)
        lines.append(f"| {sub} | {d} (n={int(g['n'].iloc[0])}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def bands(data):
    """{nhãn: (mean, std)} theo thế hệ."""
    G = min(v["curves"].shape[2] for v in data.values())
    S = min(v["curves"].shape[0] for v in data.values())
    out = {}
    if S > 1:
        for lb, v in data.items():
            per_seed = v["curves"][:, :, :G].mean(axis=1)          # (S, G)
            out[lb] = (per_seed.mean(axis=0), per_seed.std(axis=0))
        return out
    # 1 seed: Cousineau-Morey - bỏ mức HV riêng của từng instance (trung bình qua các phương pháp)
    inst = np.mean([v["curves"][0, :, :G] for v in data.values()], axis=0)    # (n, G)
    k = len(data)
    corr = np.sqrt(k / (k - 1)) if k > 1 else 1.0
    for lb, v in data.items():
        M = v["curves"][0, :, :G]
        out[lb] = (M.mean(axis=0), (M - inst + inst.mean(axis=0)).std(axis=0) * corr)
    return out


def panel_title(sub, names, dists=None):
    t = f"{sub.split('/')[-1].lstrip('N')} nodes"
    if len(names) == 1:
        return f"{t} - {Path(names[0]).stem}"
    if dists:
        return f"{t} ({', '.join(dists)})"
    return t


def plot(all_data, out_path: Path, ystep=0.0, dists=None, max_cols=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(lb for _, data in all_data.values() for lb in data))
    cmap = plt.get_cmap("tab10").colors
    color = {lb: cmap[i % 10] for i, lb in enumerate(labels)}
    subs = [s for s, (names, _) in all_data.items() if names]
    cols = min(len(subs), max_cols)
    rows = (len(subs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.6 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.flat[len(subs):]:
        ax.axis("off")
    for ax, sub in zip(axes.flat, subs):
        lo_y, hi_y, G = np.inf, -np.inf, 0
        for lb, (mean, std) in bands(all_data[sub][1]).items():
            x = np.arange(len(mean))
            G = len(mean)
            prop = lb == PROPOSED_LABEL
            ax.plot(x, mean, color=color[lb], lw=2.6 if prop else 2.0, label=lb, zorder=3 if prop else 2)
            ax.fill_between(x, mean - std, mean + std, color=color[lb], alpha=0.18, lw=0)
            lo_y, hi_y = min(lo_y, (mean - std).min()), max(hi_y, (mean + std).max())
        if ystep:   # trục y chia đều theo ystep, giới hạn làm tròn ra bội số của ystep
            from matplotlib.ticker import MultipleLocator
            ax.yaxis.set_major_locator(MultipleLocator(ystep))
            ax.set_ylim(np.floor(lo_y / ystep - 1e-9) * ystep, np.ceil(hi_y / ystep + 1e-9) * ystep)
        else:
            pad = 0.05 * (hi_y - lo_y)
            ax.set_ylim(lo_y - pad, hi_y + pad)
        ax.set_xlim(0, G - 1)
        ax.set_title(panel_title(sub, all_data[sub][0], dists), fontsize=15)
        ax.set_xlabel("Generation", fontsize=15)
        ax.grid(True, linestyle="--", alpha=0.6)
    for r in range(rows):
        axes[r][0].set_ylabel("Hypervolume", fontsize=15)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0.08 / rows, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="So sánh PPOPS với các thuật toán moo (HV theo phân bố)")
    ap.add_argument("--subfolder", nargs="+", default=["L/N100", "L/N200"],
                    help="bộ dữ liệu, vd L/N100 S/N10; thư mục cha (L, S) = mọi nhóm con bên trong")
    ap.add_argument("--dist", nargs="+", default=None, choices=DISTS, help="chỉ lấy các phân bố này")
    ap.add_argument("--filename", nargs="+", default=None,
                    help="chỉ lấy các instance này (vd L042_N100_C_R3 hoặc L042_N100_C_R3.json)")
    ap.add_argument("--moo", nargs="+", default=MOO_ORDER, help="Thuật toán moo")
    ap.add_argument("--seeds-dir", default=None, help="thư mục nhiều seed (vd rl/outputs/seeds5)")
    ap.add_argument("--ystep", type=float, default=0.0, help="bước chia trục HV (0 = tự động, co sát dữ liệu)")
    ap.add_argument("--tag", default=None, help="hậu tố tên file đầu ra (mặc định ghép từ bộ dữ liệu / bộ lọc)")
    args = ap.parse_args(argv)
    seeds_dir = Path(args.seeds_dir).resolve() if args.seeds_dir else None
    out_root = seeds_dir / "figs" if seeds_dir else OUT_ROOT

    all_data = {}
    for sub in expand_subfolders(args.subfolder):
        names, data = load_sub(sub, args.moo, seeds_dir, args.dist, args.filename)
        if not names:
            print(f"  {sub}: không có instance chung (sau bộ lọc), bỏ qua")
            continue
        all_data[sub] = (names, data)
        S = min(v["final"].shape[0] for v in data.values())
        print(f"{sub}: {len(names)} instance, {S} seed, {len(data)} phương pháp")
    if not all_data:
        return

    tag = args.tag or "_".join([s.replace("/", "") for s in all_data]
                               + (["".join(args.dist)] if args.dist else [])
                               + ([Path(f).stem for f in args.filename][:3] if args.filename else []))
    df = build_table(all_data)
    md = to_markdown(df)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / f"compare_o15_dist_{tag}.csv", index=False)
    png = out_root / f"compare_o15_hv_{tag}.png"
    plot(all_data, png, args.ystep, args.dist)
    print(f"\n✔ Saved {png}")


if __name__ == "__main__":
    main()
