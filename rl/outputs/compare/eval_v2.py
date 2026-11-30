"""Đánh giá mạng PPO v2 (chèn rẻ nhất + chuẩn hóa lợi thế theo instance + ưu tiên L100) so với PPO cũ, moo NSGA-II
và moo PFG-MOEA. HV tính lại từ mặt Pareto lưu trong file, cùng một cách cho mọi cấu hình (như vs_moo_nsga2.py):
o1 = 1 - f1/F1_REF, o2 = f2/F2_REF, điểm tham chiếu (1, 1).

Chạy: python rl/outputs/compare/eval_v2.py [cấu_hình ...]   (mặc định: base_s42 v2_s42; thêm base_s43 v2_s43 nếu có)
Cấu hình "moo_<thuật toán>" đọc moo/result/<thuật toán>; cấu hình khác đọc rl/outputs/compare/<cấu hình>.
"""
import json
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "moo"))
from problem import Problem  # noqa: E402

D = Path(__file__).resolve().parent
MOO = ROOT / "moo" / "result"
REF = ["moo_nsga2", "moo_pfgmoea"]
CFG = sys.argv[1:] or [c for c in ("base_s42", "v2_s42", "base_s43", "v2_s43") if (D / c).exists()]
SUBS = ["L/N100", "L/N200"]


def hv(pts, ref=(1.0, 1.0)):
    pts = sorted(tuple(p) for p in pts if p[0] < ref[0] and p[1] < ref[1])
    out, best = 0.0, ref[1]
    for x, y in pts:
        if y < best:
            out += (ref[0] - x) * (best - y)
            best = y
    return out


def load(cfg, sub, name):
    if cfg.startswith("moo_"):
        p = MOO / cfg[4:] / sub / name
        if not p.exists():
            return None
        d = json.load(open(p, encoding="utf-8"))
        return [(q["f1_total_value"], q["f2_total_energy_wh"]) for q in d["pareto_front"]], d["time"]
    p = D / cfg / sub / name
    if not p.exists():
        return None
    d = json.load(open(p, encoding="utf-8"))
    return [(q["f1"], q["f2"]) for q in d["front"]], d["time"]


rows = []
for sub in SUBS:
    names = sorted({f.name for c in CFG for f in (D / c / sub).glob("*.json")})
    for name in names:
        P = Problem(str(ROOT / "data" / "data" / sub / name))
        r = {"sub": sub, "file": name}
        for c in REF + CFG:
            got = load(c, sub, name)
            if got is None:
                continue
            F, t = got
            N = np.array([P.normalize(a, b) for a, b in F])
            r[c], r[c + "_t"], r[c + "_n"] = hv(N), t, len(F)
            r[c + "_f1max"] = max(a for a, _ in F)
        rows.append(r)

cols = REF + CFG
print("HV (ref (1,1), chuẩn hóa moo) từng instance; * = tốt nhất hàng; f1max = profit lớn nhất trên mặt Pareto")
for sub in SUBS:
    R = [r for r in rows if r["sub"] == sub]
    if not R:
        continue
    print(f"\n[{sub}]  {'instance':18s} " + " ".join(f"{c:>12s}" for c in cols) + "   f1max: " +
          " ".join(f"{c:>9s}" for c in cols))
    for r in R:
        best = max(r.get(c, -1) for c in cols)
        cells = [(f"{r[c]:.4f}" + ("*" if abs(r[c] - best) < 1e-9 else " ")) if c in r else "-" for c in cols]
        f1 = [str(r.get(c + "_f1max", "-")) for c in cols]
        print(f"          {r['file'][:18]:18s} " + " ".join(f"{x:>12s}" for x in cells) + "          " +
              " ".join(f"{x:>9s}" for x in f1))
    for grp in ("_C_", "_R_", "_RC_", ""):
        Q = [r for r in R if grp in r["file"]]
        cells = []
        for c in cols:
            v = [r[c] for r in Q if c in r]
            cells.append(f"{np.mean(v):.4f}" if v else "-")
        print(f"          {'TB ' + (grp.strip('_') or 'tất cả'):18s} " + " ".join(f"{x:>13s}" for x in cells))
    print("          thời gian TB (s)   " + " ".join(
        f"{np.mean([r[c + '_t'] for r in R if c in r]):>13.1f}" if any(c in r for r in R) else f"{'-':>13s}"
        for c in cols))

print("\nThắng/thua (HV cùng instance) và chênh lệch TB:")
for c in CFG:
    for b in REF + [x for x in CFG if x != c and x.split("_")[-1] == c.split("_")[-1]]:
        parts = []
        for sub in SUBS:
            Q = [r for r in rows if r["sub"] == sub and c in r and b in r]
            if not Q:
                continue
            w = sum(r[c] > r[b] + 1e-9 for r in Q)
            l = sum(r[c] < r[b] - 1e-9 for r in Q)
            gain = 100 * np.mean([(r[c] - r[b]) / r[b] for r in Q])
            lost = [r["file"].split("_N")[0] + "_" + r["file"].split("_")[2] for r in Q if r[c] < r[b] - 1e-9]
            parts.append(f"{sub}: {w}/{l} ({gain:+.2f}%)" + (f" thua: {','.join(lost)}" if lost else ""))
        if parts:
            print(f"  {c:9s} vs {b:12s} " + "  |  ".join(parts))
json.dump(rows, open(D / "eval_v2.json", "w", encoding="utf-8"), indent=1)
