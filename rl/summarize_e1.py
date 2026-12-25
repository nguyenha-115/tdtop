import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_hv import ROOT, rl_final_hv

MOO_RESULT, MOO_SEEDS = ROOT / "moo" / "result", ROOT / "moo" / "result_seeds"
ALGOS = ["nsga2", "nsga3", "moead", "mode", "mopso", "pfgmoea"]
LABEL = {"ppops": "PPOPS (đề xuất)", "nsga2": "NSGA-II", "nsga3": "NSGA-III", "moead": "MOEA/D",
         "mode": "MODE", "mopso": "MOPSO", "pfgmoea": "PFG-MOEA"}
SEEDS = [42, 43, 44, 45, 46]
DISTS = ["C", "R", "RC"]
TIE = 1e-6
WARN = set()


def src_dir(method, sub, seed, seeds_dir):
    if method == "ppops":
        return ROOT / "rl/outputs/compare" / ("R2_o15" if seed == 42 else f"R2_o15_s{seed}") / sub, "rl"
    if sub.startswith("L"):
        return seeds_dir / method / f"s{seed}" / sub, "moo"
    d = MOO_SEEDS / f"s{seed}" / method / sub
    if seed == 42 and not d.is_dir():
        WARN.add(f"seed 42 của {LABEL[method]} lấy từ moo/result (code cũ hơn các seed khác, chạy 5/12)")
        d = MOO_RESULT / method / sub
    return d, "moo"


def hv_of(path, kind):
    d = json.load(open(path, encoding="utf-8"))
    if kind == "rl":
        return rl_final_hv(d, path)
    return d["hypervolume"]


def load(sub, seeds_dir):
    data = {}
    for m in ["ppops"] + ALGOS:
        data[m] = {}
        for s in SEEDS:
            d, kind = src_dir(m, sub, s, seeds_dir)
            fs = sorted(d.glob("*.json")) if d.is_dir() else []
            if fs:
                data[m][s] = {f.name: hv_of(f, kind) for f in fs}
    n = max((len(v) for m in data.values() for v in m.values()), default=0)
    ok = [s for s in SEEDS if all(len(data[m].get(s, {})) == n for m in data)]
    return {m: {s: data[m][s] for s in ok} for m in data}, ok


def holm(p):
    order = np.argsort(p)
    out, run = np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def stat_table(data, seeds, mask=None):
    names = sorted(next(iter(data["ppops"].values())))
    names = [n for n in names if mask is None or mask(n)]
    res = {}
    for m in data:
        per_seed = [np.mean([data[m][s][n] for n in names]) for s in seeds]
        res[m] = (np.mean(per_seed), np.std(per_seed, ddof=1) if len(seeds) > 1 else 0.0)
    return res, names


def section(sub, seeds_dir, csv_rows):
    data, seeds = load(sub, seeds_dir)
    if not seeds:
        return f"## {sub}\n\nKhông có seed nào đủ dữ liệu cho mọi phương pháp.\n"
    names = sorted(data["ppops"][seeds[0]])
    inst = {m: np.array([np.mean([data[m][s][n] for s in seeds]) for n in names]) for m in data}
    for m in data:
        for s in seeds:
            for n in names:
                csv_rows.append((sub, m, s, n, data[m][s][n]))
    out = [f"## {sub}  ({len(names)} instance, seed {','.join(map(str, seeds))})\n"]
    tab, _ = stat_table(data, seeds)
    rank = {m: i + 1 for i, m in enumerate(sorted(tab, key=lambda m: -tab[m][0]))}
    out.append("| Phương pháp | HV TB ± std (giữa các seed) | Hạng |\n|---|---|---|")
    for m in sorted(tab, key=lambda m: rank[m]):
        out.append(f"| {LABEL[m]} | {tab[m][0]:.4f} ± {tab[m][1]:.4f} | {rank[m]} |")
    out.append("\n**Theo phân bố** (HV trung bình)\n")
    out.append("| Phương pháp | " + " | ".join(DISTS) + " |\n|---|" + "---|" * len(DISTS))
    per = {d: stat_table(data, seeds, lambda n, d=d: n.split("_")[2] == d)[0] for d in DISTS}
    for m in sorted(tab, key=lambda m: rank[m]):
        out.append(f"| {LABEL[m]} | " + " | ".join(f"{per[d][m][0]:.4f}" for d in DISTS) + " |")
    out.append("\n**Đề xuất so với từng MOEA** (cặp theo instance, Wilcoxon hai phía, Holm trong nhóm)\n")
    out.append("| MOEA | thắng/thua/hòa | ΔHV TB | p | p (Holm) | |\n|---|---|---|---|---|---|")
    rows = []
    for a in ALGOS:
        diff = inst["ppops"] - inst[a]
        w, l, t = int((diff > TIE).sum()), int((diff < -TIE).sum()), int((abs(diff) <= TIE).sum())
        try:
            p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        except ValueError:
            p = 1.0
        rows.append((a, w, l, t, diff.mean(), p))
    ph = holm(np.array([r[5] for r in rows]))
    for (a, w, l, t, dm, p), q in zip(rows, ph):
        out.append(f"| {LABEL[a]} | {w}/{l}/{t} | {dm:+.4f} | {p:.3g} | {q:.3g} | {'có ý nghĩa' if q < 0.05 else 'không'} |")
    return "\n".join(out) + "\n"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--subfolders", nargs="+", default=["S/N10", "S/N20", "S/N30", "L/N100", "L/N200"])
    ap.add_argument("--seeds-dir", type=Path, default=ROOT / "rl" / "outputs" / "seeds5")
    ap.add_argument("--out", type=Path, default=ROOT / "rl" / "outputs" / "e1")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, parts = [], ["# E1: so sánh với các MOEA, nhiều seed\n"]
    for sub in a.subfolders:
        parts.append(section(sub, a.seeds_dir, rows))
    if WARN:
        parts.append("**Cảnh báo**\n\n" + "\n".join(f"- {w}" for w in sorted(WARN)) + "\n")
    text = "\n".join(parts)
    (a.out / "e1_summary.md").write_text(text, encoding="utf-8")
    with open(a.out / "e1_hv_long.csv", "w", encoding="utf-8") as f:
        f.write("sub,method,seed,instance,hv\n")
        f.writelines(f"{s},{m},{sd},{n},{h:.8f}\n" for s, m, sd, n, h in rows)
    print(text)


if __name__ == "__main__":
    main()
