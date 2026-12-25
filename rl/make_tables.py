"""Tính lại các bảng kết quả từ file đã lưu -> in markdown ra stdout. Chạy: python rl/make_tables.py"""
import json
import pickle
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
S5, CMP = ROOT / "rl/outputs/seeds5", ROOT / "rl/outputs/compare"
SEEDS, SUBS, DISTS = range(42, 47), ["S/N10", "S/N20", "S/N30", "L/N100", "L/N200"], ["C", "R", "RC"]
MOEA = ["pfgmoea", "nsga3", "nsga2", "mode", "moead", "mopso"]
LAB = {"ppops": "PPOPS", "pfgmoea": "PFG-MOEA", "nsga3": "NSGA-III", "nsga2": "NSGA-II",
       "mode": "MODE", "moead": "MOEA/D", "mopso": "MOPSO"}
ALL = ["ppops"] + MOEA
RUN = {"ppops": "R2_o15", "rand": "rand_v2_o15"}      # mạng chính R2 best_rep.pt; mạng ngẫu nhiên v2
CACHE = {}


def names(sub):
    return sorted(f.name for f in (ROOT / "data/data" / sub).glob("*.json"))


@lru_cache(None)
def refs(sub, name):
    r = json.load(open(ROOT / "moo/result/nsga2" / sub / name, encoding="utf-8"))["hv_reference"]
    return r["f1_norm"], r["f2_wh"]


def nd(P):
    """Lọc không bị trội; P[:, 0] = o1, P[:, 1] = o2, đều cực tiểu."""
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    best = np.minimum.accumulate(np.r_[np.inf, P[:-1, 1]])
    return P[P[:, 1] < best]


def hv(P):
    P = nd(P[(P < 1).all(1)]) if len(P) else P
    return float(((np.r_[P[1:, 0], 1.0] - P[:, 0]) * (1 - P[:, 1])).sum()) if len(P) else 0.0


def igd(P, R):
    return float(np.sqrt(((R[:, None] - P[None]) ** 2).sum(-1)).min(1).mean())


def stamp(job):
    st = Path(job[0]).stat()
    return st.st_mtime_ns, st.st_size


def load(job):
    path, sub, name = job
    d = json.load(open(path, encoding="utf-8"))
    if "front" in d:
        raw, h = [(p["f1"], p["f2"]) for p in d["front"]], d["hv"]
        err = d["verify_errors"]
    else:
        raw = [(p["f1_total_value"], p["f2_total_energy_wh"]) for p in d["pareto_front"]]
        h, err = d.get("hypervolume"), len(d.get("verify_errors") or [])
    raw = np.array(raw, float)
    F1, F2 = refs(sub, name)
    P = nd(np.c_[1 - raw[:, 0] / F1, raw[:, 1] / F2])
    H = hv(P)
    return {"err": bool(err), "bad": h is not None and abs(h - H) > 1e-4, "P": P, "hv": H, "t": d.get("time", d.get("time_sec")), "f1": raw[:, 0].max(), "status": d.get("status")}


def run(path, sub, name):
    k = (path, sub, name)
    if k not in CACHE:
        CACHE[k] = load(k)
    return CACHE[k]


def prefetch():
    """Đọc trước mọi file bằng 4 tiến trình; file không đổi (mtime, cỡ) lấy từ bộ nhớ đệm trong thư mục tạm."""
    store = Path(tempfile.gettempdir()) / "tdtop_tables_v1.pkl"
    old = pickle.loads(store.read_bytes()) if store.exists() else {}
    jobs = [(str(path(m, sub, s) / n), sub, n) for sub in SUBS for n in names(sub)
            for m in ALL + ["rand"] for s in SEEDS]
    jobs += [(str(ROOT / "moo/result" / m / "L/N300" / n), "L/N300", n) for m in MOEA for n in names("L/N300")]
    now = {j: stamp(j) for j in jobs}
    CACHE.update({j: old[j][1] for j in jobs if j in old and old[j][0] == now[j]})
    todo = [j for j in jobs if j not in CACHE]
    if todo:
        with ProcessPoolExecutor(4) as ex:
            CACHE.update(zip(todo, ex.map(load, todo, chunksize=25)))
        store.write_bytes(pickle.dumps({j: (now[j], CACHE[j]) for j in jobs}))


def path(m, sub, s):
    if m in RUN:
        return CMP / (RUN[m] if s == 42 else f"{RUN[m]}_s{s}") / sub
    return (S5 / m / f"s{s}" if sub[0] == "L" else ROOT / "moo/result_seeds" / f"s{s}" / m) / sub


def get(d, sub, n):
    return run(str(d / n), sub, n)


def holm(p):
    out, cur = np.empty(len(p)), 0.0
    for i, k in enumerate(np.argsort(p)):
        cur = max(cur, min(1.0, (len(p) - i) * p[k]))
        out[k] = cur
    return out


def wl(d):
    return f"{(d > 1e-6).sum()}/{(d < -1e-6).sum()}/{(abs(d) <= 1e-6).sum()}"


def f(x, k=4, sign=False):
    return (f"{x:+.{k}f}" if sign else f"{x:.{k}f}").replace(".", ",")


def table(head, rows):
    print("\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    print()


def bold(vals, k=4, low=False, extra=None):
    b = (min if low else max)(vals)
    return [(f"**{f(v, k)}**" if v == b else f(v, k)) + (extra[i] if extra else "") for i, v in enumerate(vals)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    prefetch()
    HV, IG = {}, {}
    for sub in SUBS:
        for i, n in enumerate(names(sub)):
            R = {(m, s): get(path(m, sub, s), sub, n) for m in ALL for s in SEEDS}
            ref = nd(np.vstack([r["P"] for r in R.values()]))
            for (m, s), r in R.items():
                HV.setdefault((sub, m), np.zeros((15, 5)))[i, s - 42] = r["hv"]
                IG.setdefault((sub, m), np.zeros((15, 5)))[i, s - 42] = igd(r["P"], ref)
    print("## B1 HV")
    table(["Cỡ"] + [LAB[m] for m in ALL], [[sub] + bold([HV[sub, m].mean() for m in ALL],
          extra=[" ± " + f(HV[sub, m].mean(0).std(ddof=1)) for m in ALL]) for sub in SUBS])
    print("## B2 dHV, T/B/H, p Holm")
    rows = []
    for sub in SUBS:
        D = [HV[sub, "ppops"].mean(1) - HV[sub, m].mean(1) for m in MOEA]
        q = holm([wilcoxon(d).pvalue for d in D])
        rows.append([sub] + [f"{f(d.mean(), 4, True)} ({wl(d)}; p={f(p)})" for d, p in zip(D, q)])
    table(["Cỡ"] + [LAB[m] for m in MOEA], rows)
    print("## B3 HV theo phân bố")
    rows = []
    for sub in SUBS:
        ds = np.array([n.split("_")[2] for n in names(sub)])
        rows += [[sub, d] + bold([HV[sub, m][ds == d].mean() for m in ALL]) for d in DISTS]
    table(["Cỡ", "PB"] + [LAB[m] for m in ALL], rows)
    print("## B4 IGD x1000")
    table(["Cỡ"] + [LAB[m] for m in ALL],
          [[sub] + bold([1e3 * IG[sub, m].mean() for m in ALL], 2, True) for sub in SUBS])

    print("## B5 R2 so với mạng ngẫu nhiên v2, 5 seed")
    for other in ("rand",):
        rows = []
        for sub in SUBS:
            A, B = (np.array([[get(path(m, sub, s), sub, n)["hv"] for s in SEEDS] for n in names(sub)])
                    for m in ("ppops", other))
            ds, d = np.array([n.split("_")[2] for n in names(sub)]), (A - B).mean(1)
            rows.append([sub] + [f(x.mean()) + " ± " + f(x.mean(0).std(ddof=1)) for x in (A, B)]
                        + [f(d.mean(), 4, True), wl(d), wilcoxon(d).pvalue]
                        + [f"{f(d[ds == x].mean(), 4, True)} ({wl(d[ds == x])})" for x in DISTS]
                        + [f"{((A - B).mean(0) > 0).sum()}/5"])
        for r, q in zip(rows, holm([r[5] for r in rows])):
            r[5] = f(q)
        table(["Cỡ", "R2", other, "Δ", "T/B/H", "p Holm 5 cỡ"] + DISTS + ["seed có Δ>0"], rows)

    print("## B6 so với MILP pareto")
    for sub in ("S/N10", "S/N20"):
        ex = {p.name: run(str(p), sub, p.name) for p in sorted((ROOT / "milp/result/pareto" / sub).glob("*.json"))}
        print("bỏ (chưa Optimal):", [n for n, e in ex.items() if e["status"] != "Optimal"])
        ex = {n: e for n, e in ex.items() if e["status"] == "Optimal"}
        print(sub, len(ex), "trạng thái", {e["status"] for e in ex.values()}, "điểm TB",
              np.mean([len(e["P"]) for e in ex.values()]), "giây TB", np.mean([e["t"] for e in ex.values()]),
              "HV", np.mean([e["hv"] for e in ex.values()]))
        rows = []
        for m in ALL:
            v = []
            for n, e in ex.items():
                for s in SEEDS:
                    r = get(path(m, sub, s), sub, n)
                    hit = (abs(e["P"][:, None] - r["P"][None]).max(-1) < 1e-5).any(1).mean()
                    v.append((100 * r["hv"] / e["hv"], 1e3 * igd(r["P"], e["P"]), 100 * hit, r["hv"] - e["hv"]))
            v = np.array(v)
            rows.append([LAB[m], f(v[:, 0].mean(), 2), f(v[:, 0].min(), 2), f(v[:, 1].mean(), 2),
                         f(v[:, 2].mean(), 1), f"{v[:, 3].max():.1e}"])
        table(["PP", "HV %", "HV % min", "IGD e3", "% điểm", "max(HV-HV*)"], rows)

    print("## B7 f1 lớn nhất")
    rows = []
    for sub in SUBS[:4]:
        col = {}
        for m in ALL:
            F = np.array([[get(path(m, sub, s), sub, n)["f1"] for s in SEEDS] for n in names(sub)])
            col[m] = F.mean(1)
            if m == "ppops":
                col["ppops*"] = F.max(1)
        milp = "–"
        if sub[0] == "S":
            q = [json.load(open(ROOT / "milp/result/f1" / sub / n, encoding="utf-8")) for n in names(sub)]
            milp = f(np.mean([x["objective"] for x in q]), 1) + str({x["status"] for x in q})
        rows.append([sub, milp] + [f(np.mean(v), 1) for v in col.values()])
    table(["Cỡ", "MILP"] + list(col), rows)

    print("## B8 L/N300, seed 42")
    N3 = {m: [run(str(ROOT / "moo/result" / m / "L/N300" / n), "L/N300", n) for n in names("L/N300")] for m in MOEA}
    ds = np.array([n.split("_")[2] for n in names("L/N300")])
    rows = []
    for m in MOEA:
        h = np.array([r["hv"] for r in N3[m]])
        rows.append([LAB[m], f(h.mean())] + [f(h[ds == d].mean()) for d in DISTS] +
                    [f(np.mean([r["f1"] for r in N3[m]]), 0), f(np.mean([r["t"] for r in N3[m]]), 0)])
    table(["PP", "HV"] + DISTS + ["f1max", "giây"], rows)

    print("## B9 thời gian (s), TB 5 seed")
    table(["Cỡ"] + [LAB[m] for m in ALL], [[sub] + [f(np.mean([get(path(m, sub, s), sub, n)["t"] for s in SEEDS
          for n in names(sub)]), 0) for m in ALL] for sub in SUBS])
    print("Kiểm tra:", len(CACHE), "file; HV lệch file:", sum(r["bad"] for r in CACHE.values()),
          "; lỗi ràng buộc:", sum(r["err"] for r in CACHE.values()))


if __name__ == "__main__":
    main()
