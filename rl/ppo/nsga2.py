"""NSGA-II + PPO: mạng PPO đã huấn luyện (cố định) làm toán tử O1-O3, cộng tìm kiếm cục bộ O4/O5.
(Chuyển từ bản dùng chung với mạng POMO cũ - nay đã xóa; thuật toán giữ nguyên.)

Chạy (từ thư mục gốc dự án):
    python -m rl.ppo.nsga2 --subfolder S/N10
    python -m rl.ppo.nsga2 --subfolder S/N10 --filename S042_N10_R_R3.json --ckpt rl/outputs/ppo/checkpoints/best.pt
Tham số mặc định ở mục `ppo.nsga2` của rl/config.yaml; dòng lệnh ghi đè.

Phần tham khảo PFG-MOEA (moo/moo_algorithm/pfg_moea.py), khung vẫn là NSGA-II (chọn lọc môi trường rank + crowding):
    --mating pfg     chọn cha cho O2-O5 theo lưới mặt Pareto (GK ô mỗi mục tiêu): cha lấy đều theo ô, cặp O3 ở hai ô
                     kề nhau, lambda con = trung bình lambda hai cha        (--mating tournament = giải đấu NSGA-II)
    --pls            O4 = tìm kiếm cục bộ Pareto: thêm phép đổi nút vào/ra, nhận bước trội, mọi lời giải trung gian
                     vào được archive là con (lấp khoảng trống của mặt)
    --o4-archive p   tỉ lệ cha O4 lấy từ archive (= mặt hiện tại) theo lưới PFG
Baseline/ablation:
    --ckpt none --ops O3 O4      NSGA-II không dùng mạng học (PPONet khởi tạo ngẫu nhiên, chỉ O3, O4)
    --ops O1 --gen 1             chính sách thuần (chỉ lấy mẫu O1, không tiến hóa)
"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "rl.ppo"

import argparse
import json
import time

import numpy as np
import torch

from . import operators as ops
from .common import DATA_ROOT, N_AUG, RL_DIR, Instance, das_dennis, load_config, moo_utils, set_seed
from .env import Env
from .lns import Front, lns_chain
from .model import PPONet
from .sol import assign_lambda, build_state, crowding, hv2d, nd_mask, nd_sort

HV_REF = (1.0, 1.0)   # cùng thang với moo (file cũ trước đây dùng (1.1, 1.1), không có trường "hv_ref")


# ====================================================================
# Archive không giới hạn (Mệnh đề 6: HV đơn điệu)
# ====================================================================
class Archive:
    def __init__(self):
        self.sols = []
        self._F = None          # nhớ đệm objs() (would_enter được gọi rất nhiều giữa hai lần add)

    def objs(self):
        if self._F is None:
            self._F = np.array([s.obj for s in self.sols]) if self.sols else np.zeros((0, 2))
        return self._F

    def would_enter(self, s):
        """s có không bị trội (và không trùng điểm) bởi archive hiện tại không."""
        F = self.objs()
        if len(F) == 0:
            return True
        dominated = ((F <= s.obj).all(1) & (F < s.obj).any(1)).any() or (F == s.obj).all(1).any()
        return not dominated

    def add(self, sols):
        merged = self.sols + [s for s in sols if s.feasible]
        if not merged:
            return
        F = np.array([s.obj for s in merged])
        keep = np.flatnonzero(nd_mask(F))
        seen, out = set(), []
        for i in keep:
            key = (round(F[i, 0], 9), round(F[i, 1], 9))
            if key not in seen:
                seen.add(key)
                out.append(merged[i])
        self.sols = out
        self._F = None

    def hv(self):
        return hv2d(self.objs(), HV_REF)


# ====================================================================
# NSGA-II
# ====================================================================
def rank_crowd(pop):
    F = np.array([s.obj for s in pop])
    for r, idx in enumerate(nd_sort(F)):
        cd = crowding(F[idx])
        for i, c in zip(idx, cd):
            pop[i].rank, pop[i].crowd = r, c


def nsga2_select(pool, n):
    F = np.array([s.obj for s in pool])
    out = []
    for idx in nd_sort(F):
        if len(out) + len(idx) <= n:
            out += [pool[i] for i in idx]
        else:
            cd = crowding(F[idx])
            order = np.argsort(-cd, kind="stable")[: n - len(out)]
            out += [pool[idx[i]] for i in order]
            break
        if len(out) == n:
            break
    return out


def tournament(pop, rng):
    a, b = pop[rng.integers(len(pop))], pop[rng.integers(len(pop))]
    return a if (a.rank, -a.crowd) <= (b.rank, -b.crowd) else b


class PFGMating:
    """Chọn cha theo lưới mặt Pareto của PFG-MOEA (moo/moo_algorithm/pfg_moea.py: Generation_PFG).
    Mỗi mục tiêu j chia [knee_j - sigma, nadir_j + sigma] thành GK ô; ô của cá thể theo tọa độ thứ j.
      pick(): chọn mục tiêu ngẫu nhiên, một ô không rỗng đều nhau, rồi giải đấu trong ô
              -> cha phủ đều dọc mặt (tournament toàn cục dồn về vùng có crowding lớn ở hai đầu)
      pair(): như PFG-MOEA, cặp cha ở hai ô KỀ NHAU (i, i+1) theo cùng một mục tiêu -> con nằm giữa hai cha
    """

    def __init__(self, pop, rng, GK=10, sigma=0.01):
        self.pop, self.rng = pop, rng
        F = np.array([s.obj for s in pop], dtype=float)
        knee, nadir = F.min(0), F.max(0)
        d = (nadir - knee + 2 * sigma) / GK
        G = np.clip(np.floor_divide(F - knee + sigma, d), 0, GK - 1).astype(int)
        self.cells = [[np.flatnonzero(G[:, j] == c) for c in range(GK)] for j in range(F.shape[1])]
        self.nonempty = [[c for c in range(GK) if len(cl[c])] for cl in self.cells]
        self.adj = [[c for c in range(GK - 1) if len(cl[c]) and len(cl[c + 1])] for cl in self.cells]

    def _from(self, idx):
        a, b = idx[self.rng.integers(len(idx))], idx[self.rng.integers(len(idx))]
        pa, pb = self.pop[a], self.pop[b]
        return pa if (pa.rank, -pa.crowd) <= (pb.rank, -pb.crowd) else pb

    def pick(self):
        j = int(self.rng.integers(len(self.cells)))
        if not self.nonempty[j]:
            return tournament(self.pop, self.rng)
        c = self.nonempty[j][self.rng.integers(len(self.nonempty[j]))]
        return self._from(self.cells[j][c])

    def pair(self):
        j = int(self.rng.integers(len(self.cells)))
        if not self.adj[j]:
            return tournament(self.pop, self.rng), tournament(self.pop, self.rng)
        c = self.adj[j][self.rng.integers(len(self.adj[j]))]
        return self._from(self.cells[j][c]), self._from(self.cells[j][c + 1])


def mid_lam(a, b, ctx):
    """lambda của con O3 = trung bình lambda hai cha (con nằm giữa hai cha trên mặt)."""
    if a.lam is None or b.lam is None:
        return a.lam if a.lam is not None else (b.lam if b.lam is not None else ctx.random_lam())
    w = 0.5 * (float(a.lam[0]) + float(b.lam[0]))
    return (w, 1.0 - w)


class OperatorSelector:
    """Chọn toán tử thích nghi theo tỉ lệ sinh con vào được archive (có decay)."""

    def __init__(self, names, floor=0.05):
        self.names, self.floor = list(names), floor
        self.succ = {o: 1.0 for o in names}
        self.tot = {o: 2.0 for o in names}

    def probs(self):
        r = np.array([self.succ[o] / self.tot[o] for o in self.names])
        p = r / r.sum()
        p = np.maximum(p, self.floor)
        return p / p.sum()

    def update(self, name, n, ok):
        self.succ[name] += ok
        self.tot[name] += n

    def decay(self, f=0.9):
        for o in self.names:
            self.succ[o] = 1.0 + (self.succ[o] - 1.0) * f
            self.tot[o] = 2.0 + (self.tot[o] - 2.0) * f


# ====================================================================
# Khởi tạo / sinh con
# ====================================================================
def init_population(ctx, n_pop, Lam, max_rounds=6):
    rng = ctx.rng
    pop, sigs = [], set()
    for rd in range(max_rounds):
        need = n_pop - len(pop)
        if need <= 0:
            break
        lams = Lam[rng.integers(len(Lam), size=need)] if rd else Lam[np.linspace(0, len(Lam) - 1, need).astype(int)]
        half = need // 2 if rd == 0 else 0
        sols = ops.o1_sample(ctx, lams[:half], greedy=True) + ops.o1_sample(ctx, lams[half:], greedy=False)
        for s, l in zip(sols, lams):
            if s.feasible and s.sig not in sigs:
                s.lam, s.op = l, "init"
                sigs.add(s.sig)
                pop.append(s)
    return pop


def targeted_lams(ctx, archive, n, Lam):
    """O1 nhắm vào vùng thưa: chọn điểm archive có crowding lớn, dùng lambda của nó (cộng nhiễu nhẹ)."""
    rng = ctx.rng
    if len(archive.sols) < 3:
        return Lam[rng.integers(len(Lam), size=n)]
    cd = crowding(archive.objs())
    cd = np.minimum(cd, 10.0) + 1e-6
    idx = rng.choice(len(archive.sols), size=n, p=cd / cd.sum())
    out = []
    for i in idx:
        lam = archive.sols[i].lam if archive.sols[i].lam is not None else Lam[rng.integers(len(Lam))]
        a = float(np.clip(lam[0] + rng.normal(0, 0.05), 0.0, 1.0))
        out.append((a, 1.0 - a))
    return np.array(out)


def make_children(ctx, pop, archive, counts, args, Lam):
    rng = ctx.rng
    kids = []
    if args.mating == "pfg":
        mt = PFGMating(pop, rng, args.GK, args.sigma)
        pick, pair = mt.pick, mt.pair
    else:
        pick = lambda: tournament(pop, rng)
        pair = lambda: (tournament(pop, rng), tournament(pop, rng))
    if counts.get("O1", 0):
        n = counts["O1"]
        h = n // 2
        lams = np.concatenate([Lam[rng.integers(len(Lam), size=h)], targeted_lams(ctx, archive, n - h, Lam)])
        for s in ops.o1_sample(ctx, lams):
            s.op = "O1"
            kids.append(s)
    if counts.get("O2", 0):
        par = [pick() for _ in range(counts["O2"])]
        rho = rng.uniform(*args.rho)
        for s in ops.o2_destroy_rebuild(ctx, par, [p.lam if p.lam is not None else ctx.random_lam() for p in par], rho,
                                        args.o2_route):
            s.op = "O2"
            kids.append(s)
    if counts.get("O3", 0):
        pairs = [pair() for _ in range(counts["O3"])]
        lams = [mid_lam(a, b, ctx) if args.mating == "pfg" else (a.lam if a.lam is not None else ctx.random_lam())
                for a, b in pairs]
        for s in ops.o3_route_crossover(ctx, pairs, lams):
            s.op = "O3"
            kids.append(s)
    apick = pick      # O4 trên archive (= mặt Pareto hiện tại) theo lưới PFG: tìm kiếm cục bộ Pareto phủ đều mặt
    if args.mating == "pfg" and args.o4_archive > 0 and len(archive.sols) >= 3:
        amt = PFGMating(archive.sols, rng, args.GK, args.sigma)
        apick = lambda: amt.pick() if rng.random() < args.o4_archive else pick()
    top = max(archive.sols, key=lambda s: s.f1) if archive.sols else None
    for _ in range(counts.get("O4", 0)):
        if top is not None and rng.random() < args.o4_extreme:
            # tăng cường đầu f1 lớn của mặt (lưới PFG không ưu tiên điểm biên như crowding của NSGA-II)
            p, lam = top, (0.99, 0.01)
        else:
            p = apick()
            lam = p.lam if p.lam is not None else ctx.random_lam()
        for s in ops.o4_local_search(ctx, p, lam, args.ls_steps, archive.would_enter if args.pls else None,
                                     args.o4_route):
            s.lam, s.op = lam, "O4"
            kids.append(s)
    if args.polish > 0:   # đánh bóng con do mạng sinh ra (O1-O3)
        idx = [i for i, k in enumerate(kids) if k.op in ("O1", "O2", "O3") and rng.random() < args.polish]
        for i, s in zip(idx, ops.polish_sols(ctx, [kids[i] for i in idx])):
            kids[i] = s
    if counts.get("O5", 0):
        n_par = max(1, int(np.ceil(counts["O5"] / (1 + 2 * args.o5_steps))))
        for s in ops.o5_pareto_ladder(ctx, sparse_parents(ctx, archive, pop, n_par, pick), args.o5_steps):
            s.op = "O5"
            kids.append(s)
    return kids


def lns_children(ctx, pop, archive, args):
    """O6: `lns` chuỗi LNS mỗi thế hệ (ngân sách cố định, ngoài bộ chọn toán tử thích nghi vì mỗi chuỗi trả về
    nhiều con). Cha lấy từ archive theo lưới PFG, tỉ lệ lns_extreme là điểm f1 lớn nhất; lns_route = xác suất đổi
    lộ trình xe trước khi phá-xây."""
    rng = ctx.rng
    if args.lns <= 0 or not archive.sols:
        return []
    front = Front(archive.objs())
    mt = PFGMating(archive.sols, rng, args.GK, args.sigma)
    top = max(archive.sols, key=lambda s: s.f1)
    kids = []
    for _ in range(args.lns):
        if rng.random() < args.lns_extreme:
            p, lam = top, (0.99, 0.01)
        else:
            p = mt.pick()
            lam = p.lam if p.lam is not None else ctx.random_lam()
            a = float(np.clip(lam[0] + rng.normal(0, 0.03), 0.01, 0.995))
            lam = (a, 1.0 - a)
        routes = arcs = None
        if rng.random() < args.lns_route:
            routes = ops.mut_route(ctx, p.routes)
            arcs, _ = ops.carry_sorties(ctx.inst, routes, [p])
            if ops.build_state(ctx.inst.P, routes, arcs) is None:
                arcs = {}
        for s in lns_chain(ctx, p, lam, front, args.lns_iters, routes=routes, arcs=arcs):
            s.lam, s.op = lam, "O6"
            kids.append(s)
    return kids


def sparse_parents(ctx, archive, pop, n, pick=None):
    """Cha cho O5: nửa từ archive theo crowding (vùng thưa của mặt Pareto), nửa từ quần thể (pick: lưới PFG
    hoặc giải đấu)."""
    rng = ctx.rng
    pick = pick or (lambda: tournament(pop, rng))
    out = [pick() for _ in range(n - n // 2)]
    if len(archive.sols) >= 3:
        cd = np.minimum(crowding(archive.objs()), 10.0) + 1e-6
        out += [archive.sols[i] for i in rng.choice(len(archive.sols), size=n // 2, p=cd / cd.sum())]
    else:
        out += [pick() for _ in range(n // 2)]
    return out


# ====================================================================
# Thuật toán tổng thể
# ====================================================================
def run(inst, policy, args, log=print):
    P = inst.P
    rng = np.random.default_rng(args.seed)
    Lam = das_dennis(args.M)
    policy.eval()
    t0 = time.time()
    ctx = ops.Ctx(inst, policy, rng, Lam, 1 if args.no_aug else N_AUG, args.scalar)

    pop = init_population(ctx, args.pop, Lam)
    archive = Archive()     # archive dẫn hướng của NSGA-II + RL (dùng cho O1, O5, tín dụng toán tử)
    if args.init_heur:      # khởi tạo heuristic kiểu moo bổ sung cho quần thể đầu
        sigs0 = {s.sig for s in pop}
        heur = [s for s in ops.heuristic_init(ctx, args.pop) if s.feasible and s.sig not in sigs0]
        archive.add(heur)
        pop = nsga2_select(pop + heur, args.pop) if pop else heur[:args.pop]
    if not pop:
        raise RuntimeError("không sinh được lời giải khả thi nào")
    archive.add(pop)
    rank_crowd(pop)
    out = archive
    hist = [(0, out.hv(), len(out.sols), time.time() - t0)]
    sel_ops = list(args.ops)
    selector = OperatorSelector(sel_ops)
    log(f"gen 0: |P|={len(pop)} |A|={len(out.sols)} HV={hist[0][1]:.4f}")
    sigs = {s.sig for s in pop} | {s.sig for s in archive.sols}

    for g in range(1, args.gen + 1):
        if args.time_limit and time.time() - t0 > args.time_limit:
            log("hết thời gian")
            break
        # gán lambda cho quần thể theo archive (Mục 6.2) - dùng cho O2/O3/O4
        Fp = np.array([[s.f1, s.f2] for s in pop])
        Fa = np.array([[s.f1, s.f2] for s in archive.sols])
        for s, l in zip(pop, assign_lambda(P, Fp, Fa, Lam, args.scalar)):
            s.lam = l
        for s, l in zip(archive.sols, assign_lambda(P, Fa, Fa, Lam, args.scalar)):
            s.lam = l
        counts = dict(zip(sel_ops, rng.multinomial(args.pop, selector.probs())))
        kids = [k for k in make_children(ctx, pop, archive, counts, args, Lam) if k.feasible]
        kids += lns_children(ctx, pop, archive, args)
        uniq = []
        for k in kids:
            if k.sig not in sigs:
                sigs.add(k.sig)
                uniq.append(k)
        # tín dụng toán tử: con vào được archive
        sel_n = {o: 0 for o in sel_ops}
        sel_ok = {o: 0 for o in sel_ops}
        for k in uniq:
            if k.op not in sel_n:
                continue
            sel_n[k.op] += 1
            sel_ok[k.op] += int(archive.would_enter(k))
        for o in sel_ops:
            selector.update(o, sel_n[o], sel_ok[o])
        selector.decay()
        archive.add(uniq)
        pop = nsga2_select(pop + uniq, args.pop)
        rank_crowd(pop)
        hist.append((g, out.hv(), len(out.sols), time.time() - t0))
        if g % args.log_every == 0 or g == args.gen:
            pr = ",".join(f"{o}:{p:.2f}" for o, p in zip(sel_ops, selector.probs()))
            log(f"gen {g}: |A|={len(out.sols)} HV={hist[-1][1]:.4f} new={len(uniq)} ops[{pr}] "
                f"t={time.time() - t0:.1f}s")
    return out, hist, time.time() - t0


# ====================================================================
# CLI
# ====================================================================
def build_parser():
    """Mặc định lấy từ rl/config.yaml (mục `ppo.nsga2`); dòng lệnh ghi đè."""
    p = argparse.ArgumentParser(description="NSGA-II + PPO cho TD-TOP")
    p.add_argument("--config", type=str, default=None, help="file yaml (mặc định rl/config.yaml)")
    p.add_argument("--filename", type=str, help="vd: S042_N10_R_R3.json")
    p.add_argument("--subfolder", type=str, help="vd: S/N10")
    p.add_argument("--data-root", type=str)
    p.add_argument("--ckpt", type=str, help="checkpoint PPO; 'none' = PPONet khởi tạo ngẫu nhiên (không học)")
    p.add_argument("--pop", type=int)
    p.add_argument("--gen", type=int)
    p.add_argument("--M", type=int, help="Das-Dennis: |Lambda| = M + 1")
    p.add_argument("--ops", nargs="+", choices=list(ops.OPS))
    p.add_argument("--rho", type=float, nargs=2)
    p.add_argument("--ls-steps", type=int)
    p.add_argument("--scalar", choices=["tcheby", "weighted"],
                   help="vô hướng hóa khi gán lambda / O4 (PPO học với tổng có trọng số -> weighted)")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--polish", type=float, help="xác suất đánh bóng mỗi con của O1-O3 (0 = tắt)")
    p.add_argument("--o5-steps", type=int, help="số bước chèn / xóa của thang Pareto O5")
    p.add_argument("--mating", choices=["pfg", "tournament"],
                   help="chọn cha cho O2-O5: pfg = lưới mặt Pareto của PFG-MOEA (cặp O3 ở hai ô kề nhau); "
                        "tournament = giải đấu nhị phân của NSGA-II")
    p.add_argument("--pls", action=argparse.BooleanOptionalAction,
                   help="O4 = tìm kiếm cục bộ Pareto: trả thêm mọi lời giải trung gian vào được archive")
    p.add_argument("--o4-archive", type=float, help="tỉ lệ cha O4 lấy từ archive theo lưới PFG (0 = chỉ quần thể)")
    p.add_argument("--o2-route", type=float, help="O2: xác suất đột biến lộ trình xe tải trước khi phá-xây")
    p.add_argument("--o4-route", type=float, help="O4: xác suất mỗi bước là phép đi trên lộ trình xe tải")
    p.add_argument("--o4-extreme", type=float, help="O4: tỉ lệ lần gọi tăng cường điểm f1 lớn nhất của archive")
    p.add_argument("--lns", type=int, help="O6: số chuỗi LNS mỗi thế hệ (0 = tắt, thuật toán như trước)")
    p.add_argument("--lns-iters", type=int, help="O6: số vòng phá-xây mỗi chuỗi")
    p.add_argument("--lns-route", type=float, help="O6: xác suất đột biến lộ trình xe trước chuỗi")
    p.add_argument("--lns-extreme", type=float, help="O6: tỉ lệ chuỗi xuất phát từ điểm f1 lớn nhất")
    p.add_argument("--GK", type=int, help="PFG: số ô lưới mỗi mục tiêu")
    p.add_argument("--sigma", type=float, help="PFG: biên lưới (thang mục tiêu chuẩn hóa)")
    p.add_argument("--init-heur", action=argparse.BooleanOptionalAction,
                   help="bổ sung quần thể đầu bằng khởi tạo heuristic kiểu moo (sweep + NN / ngẫu nhiên)")
    p.add_argument("--seed", type=int)
    p.add_argument("--time-limit", type=float)
    p.add_argument("--log-every", type=int)
    p.add_argument("--out", type=str)
    p.set_defaults(data_root=str(DATA_ROOT), ckpt=str(RL_DIR / "outputs/ppo/checkpoints/best.pt"), pop=100, gen=100, M=100,
                   ops=list(ops.OPS), rho=[0.2, 0.4], ls_steps=20, scalar="weighted", polish=0.5, o5_steps=3,
                   mating="pfg", GK=10, sigma=0.01, pls=True, o4_archive=0.5, o2_route=0.3, o4_route=0.3,
                   o4_extreme=0.1, lns=0, lns_iters=30, lns_route=0.3, lns_extreme=0.2, init_heur=True, seed=42, time_limit=None, log_every=5, out=str(RL_DIR / "outputs/ppo_nsga2"))
    cfg_path = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else None
    p.set_defaults(**load_config("nsga2", cfg_path))
    return p


def load_policy(args):
    """Mạng PPO từ checkpoint; 'none' = PPONet khởi tạo ngẫu nhiên (seed cố định, dựng sortie bằng chèn rẻ nhất)."""
    if str(args.ckpt).lower() == "none":
        torch.manual_seed(args.seed)
        Env.INSERT = True
        return PPONet()
    net, _ = PPONet.load(args.ckpt)
    return net


def collect_files(args):
    root = Path(args.data_root)
    base = root / args.subfolder if args.subfolder else root
    if args.filename:
        return [base / args.filename]
    return sorted(base.rglob("*.json"))


def solution_record(P, s):
    return {"f1": s.f1, "f2": s.f2, "routes": s.routes,
            "sorties": [{"truck": k, "arc": i, "nodes": seq} for (k, i), v in sorted(s.arcs.items()) for seq in v]}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)     # mặc định / config: tuyệt đối; dòng lệnh: tính từ thư mục hiện tại
    args.out = str(Path(args.out).resolve())
    if str(args.ckpt).lower() != "none":
        args.ckpt = str(Path(args.ckpt).resolve())
    set_seed(args.seed)
    torch.set_grad_enabled(False)
    mu = moo_utils()
    files = collect_files(args)
    if not files:
        raise SystemExit("không tìm thấy file instance")
    for f in files:
        inst = Instance(f)
        P = inst.P
        policy = load_policy(args)
        print(f"=== {f.name}: |N1|={P.num_road} |V2|={P.num_info} K={P.num_trucks} ===", flush=True)
        archive, hist, el = run(inst, policy, args, log=lambda m: print(m, flush=True))
        errs = 0
        for s in archive.sols:
            errs += len(mu.verify_solution(P, mu.to_solution(build_state(P, s.routes, s.arcs))))
        front = sorted(archive.sols, key=lambda s: s.f1)
        print(f"-> {len(front)} điểm Pareto, HV={archive.hv():.4f}, thời gian {el:.1f}s, lỗi verify={errs}", flush=True)
        res = {"instance": f.name, "mode": "offline", "ckpt": str(args.ckpt), "ops": args.ops,
               "init_heur": bool(args.init_heur), "mating": args.mating,
               "lns": [args.lns, args.lns_iters, args.lns_route, args.lns_extreme], "pop": args.pop, "seed": args.seed,
               "time": el, "hv": archive.hv(), "hv_ref": list(HV_REF),
               "verify_errors": errs, "history": [{"gen": g, "hv": h, "archive": a, "t": t} for g, h, a, t in hist],
               "front": [solution_record(P, s) for s in front]}
        out = Path(args.out) / (args.subfolder or "") / f"{f.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False)
        print(f"   đã lưu {out}", flush=True)


if __name__ == "__main__":
    main()
