import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RL = ROOT / "rl"
DATA = ROOT / "data" / "data"
OUT = RL / "outputs" / "compare"
MOO_SEEDS = ROOT / "moo" / "result_seeds"  # bản định dạng moo, tách khỏi kết quả moo/result
CKPT = RL / "outputs" / "ppo" / "checkpoints" / "best.pt"

COMMON = ["--pop", "100", "--gen", "100", "--log-every", "10"]
SEED = 42


def tag(cfg):
    """Tên thư mục kết quả: seed 42 giữ tên cấu hình, seed khác thêm hậu tố _s<seed>."""
    return cfg if SEED == 42 else f"{cfg}_s{SEED}"


def moo_dst(cfg, sub):
    """moo/result_seeds/s<seed>/<cfg>/<sub> (không ghi vào moo/result)."""
    return MOO_SEEDS / f"s{SEED}" / cfg / sub
CONFIGS = {
    "rl_rand": ["--ckpt", "none", "--ops", "O3", "O4"],
    "ppo_o14": ["--ckpt", str(CKPT), "--ops", "O1", "O2", "O3", "O4"],
    "ppo_o15": ["--ckpt", str(CKPT), "--ops", "O1", "O2", "O3", "O4", "O5"],
}
SUBFOLDERS = ["S/N10", "S/N20", "S/N30", "L/N100", "L/N200"]


EXTRA, TIME_FROM = [], None      # --nsga2-args / --time-from


def run_one(cfg, sub, f):
    out_dir = OUT / tag(cfg)
    res = out_dir / sub / f.name
    if res.exists():
        return cfg, sub, f.name, "skip", 0.0
    log = OUT / "logs" / tag(cfg) / sub / (f.stem + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "rl.ppo.nsga2", *CONFIGS[cfg], *COMMON, "--seed", str(SEED),
           "--subfolder", sub, "--filename", f.name, "--out", str(out_dir), *EXTRA]
    if TIME_FROM:
        with open(OUT / TIME_FROM / sub / f.name, encoding="utf-8") as fh:
            cmd += ["--time-limit", f"{json.load(fh)['time']:.1f}"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    return cfg, sub, f.name, "ok" if rc == 0 and res.exists() else f"FAIL rc={rc}", time.time() - t0


def convert(cfg, sub, path):
    """Định dạng rl/ppo/nsga2 -> định dạng moo (pareto_front, history theo thế hệ) cho moo/compare.py."""
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
    ok = r.get("verify_errors", 0) == 0
    front = [{"f1_total_value": p["f1"], "f2_total_energy_wh": p["f2"], "violation_h": 0.0,
              "verify_errors": [] if ok else ["verify"], "routes": p.get("routes"), "sorties": p.get("sorties")}
             for p in r["front"]]
    hist = {str(h["gen"]): {"hypervolume": h["hv"], "time": h["t"], "front_size": h["archive"]}
            for h in r.get("history", [])}
    f1s = [p["f1_total_value"] for p in front]
    f2s = [p["f2_total_energy_wh"] for p in front]
    res = {"time": r["time"], "stop_reason": None, "evaluations": None, "history": hist,
           "hypervolume": r["hv"], "hv_reference": r.get("hv_ref"), "pareto_size": len(front),
           "ideal_point": {"f1": max(f1s), "f2_wh": min(f2s)} if front else None,
           "nadir_point": {"f1": min(f1s), "f2_wh": max(f2s)} if front else None,
           "num_generations": max((h["gen"] for h in r.get("history", [])), default=0),
           "verify_errors": [] if ok else [f"{r['verify_errors']} lỗi verify"],
           "params": {"algo": cfg, "mode": r.get("mode"), "ops": r.get("ops"), "seed": SEED, "pop_size": 100,
                      "max_gen": 100, "source": str(path)},
           "pareto_front": front}
    dst = moo_dst(cfg, sub) / path.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", nargs="+", default=None, help=f"cấu hình có sẵn {list(CONFIGS)} hoặc tên của --new")
    ap.add_argument("--new", nargs="+", default=[], metavar="TÊN=CKPT",
                    help="thêm cấu hình O1-O5 với checkpoint khác, vd ppo2_o15=rl/outputs/ppo/<thư mục>/best.pt")
    ap.add_argument("--subfolders", nargs="+", default=SUBFOLDERS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--convert-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nsga2-args", default="", help='tham số thêm cho rl.ppo.nsga2, vd "--pop 100 --gen 100"')
    ap.add_argument("--time-from", default=None, metavar="CFG",
                    help="giới hạn thời gian mỗi instance = thời gian chạy của cấu hình CFG trên instance đó")
    a = ap.parse_args()
    global EXTRA, TIME_FROM
    EXTRA, TIME_FROM = a.nsga2_args.split(), a.time_from
    for spec in a.new:
        name, ck = spec.split("=", 1)
        CONFIGS[name] = ["--ckpt", str(Path(ck).resolve()), "--ops", "O1", "O2", "O3", "O4", "O5"]
    a.cfg = a.cfg or list(CONFIGS)
    bad = [c for c in a.cfg if c not in CONFIGS]
    if bad:
        raise SystemExit(f"cấu hình không có: {bad}")
    global SEED
    SEED = a.seed

    if not a.convert_only:
        # L trước S để cân tải
        jobs = [(c, s, f) for c in a.cfg
                for s in sorted(a.subfolders, key=lambda s: s[0] != "L")
                for f in sorted((DATA / s).glob("*.json"))]
        print(f"{len(jobs)} lượt chạy, {a.workers} tiến trình song song -> {OUT}", flush=True)
        t0, done = time.time(), 0
        with ThreadPoolExecutor(a.workers) as ex:
            for fut in as_completed([ex.submit(run_one, *j) for j in jobs]):
                c, s, n, st, dt = fut.result()
                done += 1
                print(f"[{done}/{len(jobs)} {time.time() - t0:.0f}s] {tag(c)} {s}/{n}: {st} ({dt:.0f}s)", flush=True)

    n = 0
    for c in a.cfg:
        for s in a.subfolders:
            for p in sorted((OUT / tag(c) / s).glob("*.json")):
                convert(c, s, p)
                n += 1
    print(f"đã chuyển {n} file sang {moo_dst('<cfg>', '')}", flush=True)


if __name__ == "__main__":
    main()
