"""Chạy các thuật toán của moo với nhiều seed, ghi vào moo/result_seeds/s<seed>/<algo>/<sub>/<file>.json.

Không sửa code moo và không chạm vào moo/result: mỗi lượt là một tiến trình con gọi utils.main()
sau khi đổi utils.RESULT_ROOT sang thư mục seed. Tham số giữ mặc định của moo (pop 100, gen 100),
giống các kết quả seed 42 trong moo/result.

    python rl/exp_moo_seeds.py --algo nsga2 pfgmoea --seeds 42 43 44 45 46 --workers 2
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOO = ROOT / "moo"
DATA = ROOT / "data" / "data"
SEEDS_ROOT = MOO / "result_seeds"
LOGS = ROOT / "rl" / "outputs" / "compare" / "logs_moo_seeds"
SUBFOLDERS = ["S/N10", "S/N20", "S/N30", "L/N100", "L/N200"]

CODE = ("import sys, utils; from pathlib import Path; "
        "utils.RESULT_ROOT = Path(sys.argv[1]); utils.main(sys.argv[2:])")


def run_one(algo, seed, sub, f):
    root = SEEDS_ROOT / f"s{seed}"
    res = root / algo / sub / f.name
    if res.exists():
        return algo, seed, sub, f.name, "skip", 0.0
    log = LOGS / f"s{seed}" / algo / sub / (f.stem + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-c", CODE, str(root), "--algo", algo, "--seed", str(seed),
           "--subfolder", sub, "--filename", f.name]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=MOO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    return algo, seed, sub, f.name, "ok" if rc == 0 and res.exists() else f"FAIL rc={rc}", time.time() - t0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", nargs="+", default=["nsga2", "pfgmoea"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--subfolders", nargs="+", default=SUBFOLDERS)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    # L trước S để cân tải
    jobs = [(al, sd, s, f) for sd in a.seeds for al in a.algo
            for s in sorted(a.subfolders, key=lambda s: s[0] != "L")
            for f in sorted((DATA / s).glob("*.json"))]
    print(f"{len(jobs)} lượt chạy, {a.workers} tiến trình song song -> {SEEDS_ROOT}", flush=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(run_one, *j) for j in jobs]):
            al, sd, s, n, st, dt = fut.result()
            done += 1
            print(f"[{done}/{len(jobs)} {time.time() - t0:.0f}s] s{sd} {al} {s}/{n}: {st} ({dt:.0f}s)", flush=True)
    print("xong", flush=True)


if __name__ == "__main__":
    main()
