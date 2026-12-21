import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "rl" / "outputs" / "compare" / "logs_moo_seeds"
MOO_RESULT = ROOT / "moo" / "result"
OUT = ROOT / "moo" / "result_seeds"
PT = re.compile(r"^\s+f1=\s*(\d+)\s+f2=\s*([\d.]+) Wh")
DONE = re.compile(r"Completed in ([\d.]+)s, (\d+) evaluations, (\d+) generations")
INFO = re.compile(r"Pareto front: (\d+) solutions, HV=([\d.]+)")


def hv2d(pts):
    hv, best = 0.0, 1.0
    for x, y in sorted(p for p in pts if p[0] < 1 and p[1] < 1):
        if y < best:
            hv += (1 - x) * (best - y)
            best = y
    return hv


def parse(log: Path):
    pts, t, ev, gens, n, hv = [], None, None, None, None, None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := PT.match(line):
            pts.append((int(m[1]), float(m[2])))
        elif m := DONE.search(line):
            t, ev, gens = float(m[1]), int(m[2]), int(m[3])
        elif m := INFO.search(line):
            n, hv = int(m[1]), float(m[2])
    if t is None or n is None or len(pts) != n:
        raise ValueError(f"log thiếu/không đủ điểm (đọc {len(pts)}, khai báo {n})")
    return pts, t, ev, gens, hv


def convert(algo, seed, sub, log: Path, write):
    ref = json.load(open(MOO_RESULT / algo / sub / (log.stem + ".json"), encoding="utf-8"))["hv_reference"]
    f1r, f2r = ref["f1_norm"], ref["f2_wh"]
    pts, t, ev, gens, hv_log = parse(log)
    norm = [(1 - f1 / f1r, f2 / f2r) for f1, f2 in pts]
    hv = hv2d(norm)
    d = {"time": t, "stop_reason": None, "evaluations": ev, "hypervolume": hv, "hv_reference": ref,
         "pareto_size": len(pts), "num_generations": gens, "verify_errors": [], "history": {},
         "params": {"algo": algo, "seed": seed, "source": "log", "pop_size": 100, "max_gen": 100},
         "pareto_front": [{"f1_total_value": f1, "f2_total_energy_wh": f2, "objectives_normalized": list(o)}
                          for (f1, f2), o in zip(pts, norm)]}
    if write:
        p = OUT / f"s{seed}" / algo / sub / (log.stem + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(d, open(p, "w", encoding="utf-8"))
    return hv, hv_log, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", nargs="+", default=["nsga2", "pfgmoea"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[43, 44, 45, 46])
    ap.add_argument("--subfolders", nargs="+", default=["S/N10", "S/N20", "S/N30"])
    ap.add_argument("--check-only", action="store_true", help="không ghi file; với seed 42 so với moo/result")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = ap.parse_args()
    n = bad = 0
    worst = 0.0
    for seed in a.seeds:
        for algo in a.algo:
            for sub in a.subfolders:
                for log in sorted((LOGS / f"s{seed}" / algo / sub).glob("*.log")):
                    try:
                        hv, hv_log, t = convert(algo, seed, sub, log, not a.check_only)
                    except Exception as e:
                        print(f"[LỖI] s{seed} {algo} {sub}/{log.name}: {e}")
                        bad += 1
                        continue
                    n += 1
                    worst = max(worst, abs(hv - hv_log))
                    if abs(hv - hv_log) > 1e-4:
                        print(f"[!] s{seed} {algo} {sub}/{log.name}: HV tính lại {hv:.5f} != log {hv_log:.5f}")
                    if seed == 42:
                        ref = json.load(open(MOO_RESULT / algo / sub / (log.stem + ".json"), encoding="utf-8"))
                        if abs(ref["hypervolume"] - hv) > 1e-4:
                            print(f"[!] s42 {algo} {sub}/{log.name}: khác moo/result "
                                  f"({ref['hypervolume']:.5f} vs {hv:.5f})")
    print(f"{n} log đã xử lý, {bad} lỗi, sai khác HV lớn nhất so với log: {worst:.2e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
