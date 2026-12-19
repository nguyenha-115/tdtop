"""E2a: đóng góp của mạng đã học (xem md/thuc_nghiem.md, mục E2).

                 mạng đã học     mạng ngẫu nhiên
    O1-O5        ppoA2_o15       rand_o15

Hai ô chỉ khác trọng số mạng. Chạy từ thư mục gốc dự án:
    python rl/exp_e2.py                        # chạy phần còn thiếu ở seed 42 rồi in bảng
    python rl/exp_e2.py --seeds 43 44 45 46    # các seed còn lại (chạy cả bốn ô)
    python rl/exp_e2.py --report --seeds 42 43 44 45 46     # chỉ in bảng, trung bình theo seed
File đã có thì bỏ qua, nên dừng giữa chừng rồi chạy lại lệnh cũ là chạy tiếp.
Kết quả: rl/outputs/compare/<cấu hình>[_s<seed>]/<sub>/<file>.json; bảng: rl/outputs/compare/e2a.csv
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy.stats import wilcoxon

import exp_ppo_nsga2 as X

OPS = ["--ops", "O1", "O2", "O3", "O4", "O5"]
NET, RAND = ["--ckpt", str(X.CKPT)], ["--ckpt", "none"]
CFG = {
    "ppoA2_o15": NET + OPS,
    "rand_o15": RAND + OPS,
}
# (tên, cấu hình A, cấu hình B): hiệu HV = A - B
PAIRS = [("Mạng", "ppoA2_o15", "rand_o15")]


def run_all(seeds, subs, workers):
    X.CONFIGS.update(CFG)
    for seed in seeds:
        X.SEED = seed                           # run_one đọc SEED lúc chạy -> xong seed này mới sang seed sau
        # L trước S để cân tải
        jobs = [(c, s, f) for s in sorted(subs, key=lambda s: s[0] != "L")
                for f in sorted((X.DATA / s).glob("*.json")) for c in CFG
                if not (X.OUT / X.tag(c) / s / f.name).exists()]
        print(f"seed {seed}: còn {len(jobs)} lượt, {workers} tiến trình song song", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            for i, fut in enumerate(as_completed([ex.submit(X.run_one, *j) for j in jobs]), 1):
                c, s, n, st, dt = fut.result()
                print(f"[{i}/{len(jobs)} {time.time() - t0:.0f}s] s{seed} {c} {s}/{n}: {st} ({dt:.0f}s)", flush=True)


def hv_at(r, t):
    """HV của thế hệ cuối cùng hoàn thành trước thời điểm t."""
    return max((h["hv"] for h in r["history"] if h["t"] <= t + 1e-9), default=0.0)


def load(seeds, sub):
    """-> (tên instance, {cfg: [HV]}, {cfg: [thời gian]}, {cặp: [ΔHV cùng thời gian]}); trung bình qua các seed.
    Chỉ lấy instance đủ cả bốn cấu hình ở mọi seed."""
    names, HV, T, EQ = [], {c: [] for c in CFG}, {c: [] for c in CFG}, {p[0]: [] for p in PAIRS}
    for f in sorted((X.DATA / sub).glob("*.json")):
        R = {}
        for sd in seeds:
            for c in CFG:
                p = X.OUT / (c if sd == 42 else f"{c}_s{sd}") / sub / f.name
                if p.exists():
                    with open(p, encoding="utf-8") as fh:
                        R[c, sd] = json.load(fh)
        if len(R) < len(CFG) * len(seeds):
            continue
        for k, r in R.items():
            if r["verify_errors"]:
                print(f"CẢNH BÁO: {k} {sub}/{f.name} có {r['verify_errors']} lỗi ràng buộc")
        names.append(f.stem)
        for c in CFG:
            HV[c].append(np.mean([R[c, s]["hv"] for s in seeds]))
            T[c].append(np.mean([R[c, s]["time"] for s in seeds]))
        for nm, a, b in PAIRS:
            d = []
            for s in seeds:
                t = min(R[a, s]["time"], R[b, s]["time"])
                d.append(hv_at(R[a, s], t) - hv_at(R[b, s], t))
            EQ[nm].append(np.mean(d))
    return names, {c: np.array(v) for c, v in HV.items()}, {c: np.array(v) for c, v in T.items()}, \
        {k: np.array(v) for k, v in EQ.items()}


def pvalue(d):
    return wilcoxon(d).pvalue if len(d) > 1 and np.any(np.abs(d) > 1e-12) else 1.0


def holm(ps):
    out, cur = [0.0] * len(ps), 0.0
    for r, i in enumerate(np.argsort(ps)):
        cur = max(cur, min(1.0, ps[i] * (len(ps) - r)))
        out[i] = cur
    return out


def report(seeds, subs):
    rows = []
    for sub in subs:
        names, HV, T, EQ = load(seeds, sub)
        total = len(list((X.DATA / sub).glob("*.json")))
        print(f"\n=== {sub}: {len(names)}/{total} instance đủ bốn cấu hình, seed {seeds} ===")
        if not names:
            continue
        dist = np.array([n.split("_")[2] for n in names])
        for ds in ("ALL", "C", "R", "RC"):
            m = np.ones(len(names), bool) if ds == "ALL" else dist == ds
            if m.any():
                print(f"  HV {ds:<3} " + "  ".join(f"{c}={HV[c][m].mean():.5f}" for c in CFG))
        print("  giây   " + "  ".join(f"{c}={T[c].mean():.0f}" for c in CFG))
        ps = holm([pvalue(HV[a] - HV[b]) for _, a, b in PAIRS])
        for (nm, a, b), p in zip(PAIRS, ps):
            d, e = HV[a] - HV[b], EQ[nm]
            w, l = int((d > 1e-6).sum()), int((d < -1e-6).sum())
            by = " ".join(f"{ds}={d[dist == ds].mean():+.5f}" for ds in ("C", "R", "RC") if (dist == ds).any())
            timed = False
            line = (f"  {nm:<20} ΔHV={d.mean():+.5f} thắng/thua/hòa={w}/{l}/{len(d) - w - l} p(Holm)={p:.2g} "
                  f"| {by}")
            print(f"{line} | cùng thời gian ΔHV={e.mean():+.5f} {int((e > 1e-6).sum())}/{int((e < -1e-6).sum())}" if timed else line)
            rows.append([sub, nm, a, b, len(d), HV[a].mean(), HV[b].mean(), d.mean(), w, l, len(d) - w - l, p,
                         e.mean() if timed else "", T[a].mean(), T[b].mean()])
    if rows:
        out = X.OUT / "e2a.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["size", "pair", "A", "B", "n", "HV_A", "HV_B", "dHV", "win", "loss", "tie", "p_holm",
                        "dHV_equal_time", "time_A", "time_B"])
            w.writerows(rows)
        print(f"\nđã lưu {out}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--subfolders", nargs="+", default=X.SUBFOLDERS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true", help="chỉ in bảng, không chạy")
    a = ap.parse_args()
    if not a.report:
        run_all(a.seeds, a.subfolders, a.workers)
    report(a.seeds, a.subfolders)


if __name__ == "__main__":
    main()
