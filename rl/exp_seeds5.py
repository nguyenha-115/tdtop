"""Thí nghiệm 5 seed: PPO+O15 (khởi tạo kiểu moo, --no-init-net) và các thuật toán moo, trên L/N100, L/N200.

Mọi kết quả nằm riêng trong rl/outputs/seeds5/ (không chạm moo/result, moo/result_seeds, rl/outputs/compare):
    rl/outputs/seeds5/<phương pháp>/s<seed>/<sub>/<file>.json      (moo: định dạng moo; ppo_o15: định dạng rl)
    rl/outputs/seeds5/logs/<phương pháp>/s<seed>/<sub>/<file>.log
File đã có thì bỏ qua -> dừng giữa chừng rồi chạy lại đúng lệnh cũ là chạy tiếp.

    python rl/exp_seeds5.py --workers 6
    python rl/exp_seeds5.py --methods ppo_o15 --subfolders L/N100
Vẽ / bảng: python rl/compare_o15.py --seeds-dir rl/outputs/seeds5
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data"
OUT = ROOT / "rl" / "outputs" / "seeds5"
CKPT = ROOT / "rl" / "outputs" / "ppo" / "checkpoints" / "best.pt"

MOO_ALGOS = ["nsga2", "nsga3", "moead", "mode", "mopso", "pfgmoea"]
PPO = "ppo_o15"
PPO_ARGS = ["--ckpt", str(CKPT), "--ops", "O1", "O2", "O3", "O4", "O5", "--no-init-net",
            "--pop", "100", "--gen", "100", "--log-every", "10"]
MOO_CODE = ("import sys, utils; from pathlib import Path; "
            "utils.RESULT_ROOT = Path(sys.argv[1]); utils.main(sys.argv[2:])")


def run_one(method, seed, sub, f):
    root = OUT / method / f"s{seed}"
    res = root / sub / f.name
    if res.exists():
        return method, seed, sub, f.name, "skip", 0.0
    log = OUT / "logs" / method / f"s{seed}" / sub / (f.stem + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    if method == PPO:
        cmd = [sys.executable, "-m", "rl.ppo.nsga2", *PPO_ARGS, "--seed", str(seed),
               "--subfolder", sub, "--filename", f.name, "--out", str(root)]
        cwd = ROOT
    else:
        # utils.main ghi vào RESULT_ROOT/<algo>/<sub>/<file>: dùng thư mục tạm rồi đổi chỗ cho đúng cấu trúc
        tmp = OUT / "_tmp" / method / f"s{seed}"
        cmd = [sys.executable, "-c", MOO_CODE, str(tmp), "--algo", method, "--seed", str(seed),
               "--subfolder", sub, "--filename", f.name]
        cwd = ROOT / "moo"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if method != PPO:
        src = OUT / "_tmp" / method / f"s{seed}" / method / sub / f.name
        if rc == 0 and src.exists():
            res.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, res)
    return method, seed, sub, f.name, "ok" if rc == 0 and res.exists() else f"FAIL rc={rc}", time.time() - t0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=[PPO] + MOO_ALGOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--subfolders", nargs="+", default=["L/N100", "L/N200"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    # việc nặng trước (N200, PPO) để cân tải giữa các tiến trình
    def weight(j):
        m, _, s, _ = j
        return (-int(s.split("N")[-1]), m != PPO)
    jobs = sorted([(m, sd, s, f) for sd in a.seeds for m in a.methods for s in a.subfolders
                   for f in sorted((DATA / s).glob("*.json"))], key=weight)
    print(f"{len(jobs)} lượt chạy, {a.workers} tiến trình song song -> {OUT}", flush=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(run_one, *j) for j in jobs]):
            m, sd, s, n, st, dt = fut.result()
            done += 1
            print(f"[{done}/{len(jobs)} {time.time() - t0:.0f}s] s{sd} {m} {s}/{n}: {st} ({dt:.0f}s)", flush=True)
    print("xong", flush=True)


if __name__ == "__main__":
    main()
