"""val_ENTRY: đo vai trò sửa chữa (O2/O3) của mạng theo đúng tiêu chí thành công trong PPOPS.

Mỗi instance validation có:
  * một archive + quần thể trưởng thành, dựng không dùng mạng (heuristic_init + vài thế hệ O4/O5 giống PPOPS);
  * các spec O2/O3 kiểu PPOPS cố định: cha theo lưới PFG, λ theo assign_lambda, ρ ∈ [0.2, 0.4], đột biến lộ trình 0.3.
Mạng giải mã các spec bằng lấy mẫu với seed cố định; con được đánh bóng theo tập chỉ số cố định và loại trùng chữ ký.
val_ENTRY = tỉ lệ con vào được archive (đúng tiêu chí Archive.would_enter mà bộ chọn toán tử của PPOPS dùng).
"""
import multiprocessing as mp
import os
import pickle
import time
import types
from pathlib import Path

import numpy as np
import torch

from . import operators as ops
from .common import N_AUG, Instance, das_dennis
from .sol import Sol, assign_lambda, hv2d

POOL_ARGS = types.SimpleNamespace(mating="pfg", GK=10, sigma=0.01, o4_archive=0.5, o4_extreme=0.1, ls_steps=20,
                                  pls=True, o4_route=0.3, polish=0.5, o5_steps=3, rho=[0.2, 0.4], o2_route=0.3)


def _ns():
    from . import nsga2 as NS  # import muộn: nsga2 import model/operators
    return NS


class FreeCtx:
    """ctx không dùng mạng cho O4/O5, spec O2/O3, đánh bóng."""

    def __init__(self, inst, rng, Lam, destroy="sortie"):
        self.inst, self.rng, self.Lam = inst, rng, Lam
        self.scalar, self.guide_p, self.prior_cache, self.n_aug = "weighted", 0.0, {}, N_AUG
        self.destroy = destroy

    def random_lam(self):
        return self.Lam[self.rng.integers(len(self.Lam))]


class Pool:
    """Archive A + quần thể pop + tập chữ ký đã thấy của một instance (trạng thái kiểu PPOPS giữa chừng),
    dựng và nuôi chỉ bằng O4/O5 (không dùng mạng)."""

    def __init__(self, inst, A_sols, pop, seen, n_pop=100):
        NS = _ns()
        self.inst, self.n_pop = inst, n_pop
        self.A = NS.Archive()
        self.A.sols = list(A_sols)
        self.pop, self.seen = list(pop), set(seen)
        self.Lam = das_dennis(100)

    @staticmethod
    def build(inst, seed, n_pop=100, gens=8, n4=60, n5=40):
        NS = _ns()
        rng = np.random.default_rng(seed)
        Lam = das_dennis(100)
        ctx = FreeCtx(inst, rng, Lam)
        A = NS.Archive()
        seen, pop = set(), []
        for s in ops.heuristic_init(ctx, n_pop):
            if s.feasible and s.sig not in seen:
                seen.add(s.sig)
                pop.append(s)
        A.add(pop)
        pop = NS.nsga2_select(pop, n_pop)
        NS.rank_crowd(pop)
        pool = Pool(inst, A.sols, pop, seen, n_pop)
        for _ in range(gens):
            pool.evolve(n4, n5, ctx)
        return pool

    def assign(self):
        P = self.inst.P
        Fa = np.array([[s.f1, s.f2] for s in self.A.sols])
        Fp = np.array([[s.f1, s.f2] for s in self.pop])
        for s, l in zip(self.pop, assign_lambda(P, Fp, Fa, self.Lam, "weighted")):
            s.lam = l
        for s, l in zip(self.A.sols, assign_lambda(P, Fa, Fa, self.Lam, "weighted")):
            s.lam = l

    def evolve(self, n4, n5, ctx):
        """Một thế hệ O4/O5 không dùng mạng (giữ pool trưởng thành như archive PPOPS)."""
        if n4 + n5 <= 0:
            return 0
        NS = _ns()
        self.assign()
        kids = [k for k in NS.make_children(ctx, self.pop, self.A, {"O4": int(n4), "O5": int(n5)}, POOL_ARGS, self.Lam)
                if k.feasible]
        return self.add(kids)

    def add(self, sols):
        NS = _ns()
        uniq = []
        for s in sols:
            if s is not None and s.feasible and s.sig not in self.seen:
                self.seen.add(s.sig)
                uniq.append(s)
        self.A.add(uniq)
        if uniq:
            self.pop = NS.nsga2_select(self.pop + uniq, self.n_pop)
            NS.rank_crowd(self.pop)
        return len(uniq)


# ------------------------------------------------------------------ dựng cache song song (không dùng mạng)
# Cache chỉ chứa kiểu Python thuần (không có mảng numpy) -> đọc được trên máy khác, kể cả numpy < 2.

def _plain_sol(s):
    return ([[int(x) for x in r] for r in s.routes],
            {(int(k), int(i)): [[int(x) for x in q] for q in v] for (k, i), v in s.arcs.items()},
            float(s.f1), float(s.f2), bool(s.feasible), int(s.sig), (float(s.obj[0]), float(s.obj[1])),
            None if s.lam is None else (float(s.lam[0]), float(s.lam[1])), str(s.op))


def _from_plain(t):
    s = Sol.__new__(Sol)
    s.routes, s.arcs, s.f1, s.f2, s.feasible, s.sig, obj, s.lam, s.op = t
    s.obj = np.array(obj)
    s.rank, s.crowd = 0, 0.0
    return s


def _plain_spec(sp):
    return {"lam": (float(sp["lam"][0]), float(sp["lam"][1])),
            "route_guide": [[int(x) for x in r] for r in sp["route_guide"]],
            "arc_guide": {(int(k), int(i)): [[int(x) for x in q] for q in v] for (k, i), v in sp["arc_guide"].items()},
            "guide_free": bool(sp.get("guide_free", True)), "blocked": [int(x) for x in sp["blocked"]]}


def entry_state_in(st):
    d = dict(st)
    d["A"] = [_from_plain(t) for t in st["A"]]
    d["seen"] = set(st["seen"])
    return d


def _entry_job(job):
    key, path, params = job
    seed, gens, n_pop, n2, n3, vgen, destroy = (params[k] for k in ("seed", "gens", "n_pop", "n2", "n3", "vgen",
                                                                     "destroy"))
    t = time.time()
    inst = Instance(Path(path))
    pool = Pool.build(inst, seed, n_pop=n_pop, gens=gens)
    rng = np.random.default_rng(seed + 99991)
    NS = _ns()
    ctx = FreeCtx(inst, rng, pool.Lam, destroy)
    pool.assign()
    specs2, specs3 = [], []
    for _ in range(vgen):
        mt = NS.PFGMating(pool.pop, rng, POOL_ARGS.GK, POOL_ARGS.sigma)
        par = [mt.pick() for _ in range(n2 // vgen)]
        rho = float(rng.uniform(*POOL_ARGS.rho))
        specs2 += ops.o2_specs(ctx, par, [p.lam if p.lam is not None else ctx.random_lam() for p in par], rho,
                               POOL_ARGS.o2_route)
        pairs = [mt.pair() for _ in range(n3 // vgen)]
        specs3 += ops.o3_specs(ctx, pairs, [NS.mid_lam(a, b, ctx) for a, b in pairs])
    pol = rng.random(len(specs2) + len(specs3)) < POOL_ARGS.polish
    st = {"A": [_plain_sol(x) for x in pool.A.sols], "seen": [int(x) for x in pool.seen],
          "specs2": [_plain_spec(x) for x in specs2], "specs3": [_plain_spec(x) for x in specs3],
          "polish": [bool(x) for x in pol], "hvA": float(pool.A.hv())}
    return key, st, time.time() - t


def run_jobs(fn, jobs, workers, log=print, what=""):
    out = {}
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(workers) as pl:
            for i, (key, st, dt) in enumerate(pl.imap_unordered(fn, jobs)):
                out[key] = st
                log(f"  {what} {i + 1}/{len(jobs)} {Path(key).name} ({dt:.0f}s, tổng {time.time() - t0:.0f}s)")
    else:
        for i, job in enumerate(jobs):
            key, st, dt = fn(job)
            out[key] = st
            log(f"  {what} {i + 1}/{len(jobs)} {Path(key).name} ({dt:.0f}s, tổng {time.time() - t0:.0f}s)")
    return out


def file_crc(path):
    import zlib
    with open(path, "rb") as fh:
        return zlib.crc32(fh.read())


def load_or_build(cache_path, fn, jobs, workers, log=print, what=""):
    """jobs[i] = (khóa, đường dẫn tuyệt đối, params). Khóa = đường dẫn tương đối kiểu posix
    (vd 'val/S/N30/S2000_N30_C_R3.json') nên cache dùng lại được giữa các máy. Mục cache chỉ được dùng lại khi params
    (seed, số thế hệ, ..., crc nội dung file instance) khớp; không khớp -> dựng lại."""
    cache_path = Path(cache_path)
    have = {}
    if cache_path.exists():
        with open(cache_path, "rb") as fh:
            have = pickle.load(fh)
    todo = [j for j in jobs if j[0] not in have or have[j[0]].get("params") != j[2]]
    if todo:
        n_stale = sum(1 for j in todo if j[0] in have)
        log(f"dựng {what}: {len(todo)} instance (đã có {len(have) - n_stale} khớp, {n_stale} lệch tham số), "
            f"{workers} tiến trình")
        for key, st in run_jobs(fn, todo, workers, log, what).items():
            have[key] = {"params": next(j[2] for j in todo if j[0] == key), "state": st}
        tmp = cache_path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(have, fh)
        os.replace(tmp, cache_path)
    return {j[0]: have[j[0]]["state"] for j in jobs}


# ------------------------------------------------------------------ val_ENTRY

@torch.no_grad()
def evaluate_entry(net, caches, insts, seed=17):
    """val_ENTRY: con O2/O3 (spec cố định kiểu PPOPS, giải mã lấy mẫu, seed cố định, đánh bóng theo tập chỉ số cố định)
    vào được archive trưởng thành cố định. Trả về (yield = vào / số con, HV tăng thêm, chi tiết theo kích thước).
    Chạy trên bản sao RNG của torch nên không làm lệch dòng ngẫu nhiên của huấn luyện."""
    devs = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devs):
        return _evaluate_entry(net, caches, insts, seed)


def _evaluate_entry(net, caches, insts, seed):
    NS = _ns()
    Lam = das_dennis(100)
    ys, gs, by = [], [], {}
    for key, d in caches.items():
        inst = insts[key]
        ctx = ops.Ctx(inst, net, np.random.default_rng(seed), Lam, N_AUG, "weighted")
        torch.manual_seed(seed)
        specs = d["specs2"] + d["specs3"]
        sols, _ = ctx.decode(specs)
        idx = [i for i in range(len(sols)) if d["polish"][i]]
        for i, s in zip(idx, ops.polish_sols(ctx, [sols[i] for i in idx])):
            sols[i] = s
        A = NS.Archive()
        A.sols = list(d["A"])
        seen, uniq = set(d["seen"]), []
        for s in sols:
            if s.feasible and s.sig not in seen:
                seen.add(s.sig)
                uniq.append(s)
        ent = [s for s in uniq if A.would_enter(s)]
        F = A.objs()
        g = hv2d(np.vstack([F] + [s.obj[None] for s in ent])) - hv2d(F) if ent else 0.0
        y = len(ent) / max(1, len(specs))
        ys.append(y)
        gs.append(g)
        sz = Path(key).parent.parent.name + Path(key).parent.name
        by.setdefault(sz, []).append(y)
    return float(np.mean(ys)), float(np.mean(gs)), {k: float(np.mean(v)) for k, v in sorted(by.items())}
