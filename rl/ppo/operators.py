import math

import numpy as np
import torch

from .common import State
from .env import Env
from .model import collate, encode_instance, rollout
from .sol import Sol, build_state, route_time, scalarize, sortie_metrics

import local_move as lm

OPS = ("O1", "O2", "O3", "O4", "O5")


class Ctx:

    def __init__(self, inst, policy, rng, Lam, n_aug=8, scalar="weighted", chunk=1024):
        self.inst, self.policy, self.rng, self.Lam = inst, policy, rng, Lam
        self.enc = encode_instance(policy, inst, n_aug)
        self.n_aug, self.scalar, self.chunk = n_aug, scalar, chunk
        self._aug = 0
        self.guide_p = 0.0
        self.prior_cache = {}
        self.destroy = "arc"

    def next_aug(self):
        self._aug = (self._aug + 1) % self.n_aug
        return self._aug

    def random_lam(self):
        return self.Lam[self.rng.integers(len(self.Lam))]

    def to_sol(self, e):
        P = self.inst.P
        arcs = ({(k, idx): [list(s["seq"]) for s in e.st.sorties[k][idx]]
                 for k in range(P.num_trucks) for idx in range(len(e.st.tG[k])) if e.st.sorties[k][idx]}
                if e.st is not None else {})
        return Sol(P, e.routes, arcs)

    def decode(self, specs, greedy=False):
        envs = [Env(self.inst, s["lam"], aug=self.next_aug(), route_guide=s.get("route_guide"),
                    arc_guide=s.get("arc_guide"), guide_free=s.get("guide_free", True), blocked=s.get("blocked"))
                for s in specs]
        if envs:
            rollout(self.policy, self.inst, envs, H=self.enc, greedy=greedy, record=False, chunk=self.chunk)
        return [self.to_sol(e) for e in envs], envs


def o1_sample(ctx, lams, greedy=False):
    sols, _ = ctx.decode([{"lam": l} for l in lams], greedy=greedy)
    return sols


def all_arcs(routes):
    return [(k, idx) for k, r in enumerate(routes) for idx in range(len(r) + 1)]


def mut_route(ctx, routes):
    rng, K = ctx.rng, ctx.inst.K
    new = [list(r) for r in routes]
    pos = [(k, i) for k, r in enumerate(new) for i in range(len(r))]
    if len(pos) < 2:
        return new
    op = int(rng.integers(4))
    if op == 3:
        cand = [r for r in new if len(r) >= 2]
        if cand:
            cand[int(rng.integers(len(cand)))].reverse()
    elif op == 0:
        (k1, i1), (k2, i2) = [pos[j] for j in rng.choice(len(pos), 2, replace=False)]
        new[k1][i1], new[k2][i2] = new[k2][i2], new[k1][i1]
    elif op == 1:
        k1, i1 = pos[int(rng.integers(len(pos)))]
        v = new[k1].pop(i1)
        k2 = int(rng.integers(K))
        new[k2].insert(int(rng.integers(len(new[k2]) + 1)), v)
    else:
        cand = [r for r in new if len(r) >= 2]
        if cand:
            r = cand[int(rng.integers(len(cand)))]
            i, j = sorted(rng.choice(len(r), 2, replace=False))
            r[i:j + 1] = r[i:j + 1][::-1]
    fixed = repair_routes(ctx.inst, new)
    return fixed if fixed is not None else [list(r) for r in routes]


def carry_sorties(inst, child, parents):
    K = inst.K
    cmap = {}
    for k, r in enumerate(child):
        nl = [0] + r + [inst.end]
        for idx in range(len(nl) - 1):
            cmap.setdefault((nl[idx], nl[idx + 1]), []).append((k, idx))
    guide, used, cnt = {}, set(), [0] * K
    for par in parents:
        for (k, idx), seqs in par.arcs.items():
            nl = [0] + par.routes[k] + [inst.end]
            tgt = [t for t in cmap.get((nl[idx], nl[idx + 1]), []) if t not in guide]
            if not tgt:
                continue
            k2, i2 = tgt[0]
            keep = []
            for s in seqs:
                if len(keep) >= inst.R[k2] or cnt[k2] >= inst.cap[k2] or any(x in used for x in s):
                    continue
                keep.append(list(s))
                cnt[k2] += 1
                used.update(s)
            guide[(k2, i2)] = keep
    return guide, used


def destroy_arcs(ctx, arcs, src, rho, w_empty=0.25):
    """Chọn các cung bị phá của O2.
    'arc'    (cũ): đều trên mọi cung, n_del = round(rho * số cung) -> hay phá trúng cung rỗng (con = cha).
    'sortie' : n_del = round(rho * số cung có sortie), xác suất ∝ số nút trên cung (+ w_empty cho cung rỗng,
               để thỉnh thoảng mở cung rỗng cho mạng thêm sortie mới); cha rỗng -> đều trên mọi cung."""
    rng = ctx.rng
    mode = getattr(ctx, "destroy", "arc")
    if mode == "sortie":
        w = np.array([float(sum(len(s) for s in src.get(a, []))) for a in arcs])
        n_s = int((w > 0).sum())
        if n_s > 0:
            n_del = min(len(arcs), max(1, int(round(rho * n_s))))
            p = w + w_empty
            idx = rng.choice(len(arcs), n_del, replace=False, p=p / p.sum())
            return {arcs[i] for i in idx}
    n_del = min(len(arcs), max(1, int(round(rho * len(arcs)))))
    return {arcs[i] for i in rng.choice(len(arcs), n_del, replace=False)}


def o2_destroy_rebuild(ctx, parents, lams, rho, p_route=0.0):
    sols, _ = ctx.decode(o2_specs(ctx, parents, lams, rho, p_route))
    return sols


def o2_specs(ctx, parents, lams, rho, p_route=0.0):
    specs = []
    for par, lam in zip(parents, lams):
        if p_route > 0 and ctx.rng.random() < p_route:
            routes = mut_route(ctx, par.routes)
            src, _ = carry_sorties(ctx.inst, routes, [par])
        else:
            routes, src = par.routes, par.arcs
        arcs = all_arcs(routes)
        gone = destroy_arcs(ctx, arcs, src, rho)
        guide, blocked = {}, []
        for key in arcs:
            if key in gone:
                continue
            guide[key] = src.get(key, [])
            for s in guide[key]:
                blocked += s
        specs.append({"lam": lam, "route_guide": routes, "arc_guide": guide, "guide_free": True,
                      "blocked": blocked})
    return specs


def _giant(routes):
    seq = []
    for k, r in enumerate(routes):
        seq += r
        if k < len(routes) - 1:
            seq.append(-(k + 1))
    return seq


def _ox(a, b, rng):
    L = len(a)
    if L < 2:
        return list(a)
    i, j = sorted(rng.choice(L + 1, 2, replace=False))
    if i == j:
        j = min(L, j + 1)
    child = [None] * L
    child[i:j] = a[i:j]
    used = set(a[i:j])
    fill = [x for x in b if x not in used]
    it = iter(fill)
    for p in list(range(0, i)) + list(range(j, L)):
        child[p] = next(it)
    return child


def _split(seq, K):
    routes = [[]]
    for x in seq:
        if x < 0:
            routes.append([])
        else:
            routes[-1].append(x)
    while len(routes) < K:
        routes.append([])
    return routes


def repair_routes(inst, routes, iters=60):
    routes = [list(r) for r in routes]
    tG, end, T = inst.tG, inst.end, inst.T
    for _ in range(iters):
        times = [route_time(inst, r) for r in routes]
        bad = [k for k in range(len(routes)) if times[k] > T + 1e-9]
        if not bad:
            return routes
        if len(routes) == 1:
            return None
        k = max(bad, key=lambda q: times[q])
        r = routes[k]
        nl = [0] + r + [end]
        gains = [tG[nl[i], nl[i + 1]] + tG[nl[i + 1], nl[i + 2]] - tG[nl[i], nl[i + 2]] for i in range(len(r))]
        u = r.pop(int(np.argmax(gains)))
        best = None
        for q in range(len(routes)):
            if q == k:
                continue
            nq = [0] + routes[q] + [end]
            for p in range(len(nq) - 1):
                nt = times[q] + tG[nq[p], u] + tG[u, nq[p + 1]] - tG[nq[p], nq[p + 1]]
                if best is None or nt < best[0]:
                    best = (nt, q, p)
        routes[best[1]].insert(best[2], u)
    return None


def o3_route_crossover(ctx, pairs, lams):
    sols, _ = ctx.decode(o3_specs(ctx, pairs, lams))
    return sols


def o3_specs(ctx, pairs, lams):
    inst = ctx.inst
    K = inst.K
    specs = []
    for (p1, p2), lam in zip(pairs, lams):
        child = repair_routes(inst, _split(_ox(_giant(p1.routes), _giant(p2.routes), ctx.rng), K))
        if child is None:
            child = [list(r) for r in p1.routes]
        guide, used = carry_sorties(inst, child, (p1, p2))
        specs.append({"lam": lam, "route_guide": child, "arc_guide": guide, "guide_free": True,
                      "blocked": list(used)})
    return specs


def _unserved(inst, arcs):
    srv = {x for v in arcs.values() for s in v for x in s}
    return [int(v) for v, ok in zip(inst.info, inst.reach_info) if ok and int(v) not in srv]


def _random_move(inst, routes, arcs, rng, prior=None, gp=0.0):
    all_k = all_arcs(routes)
    new = {k: [list(s) for s in v] for k, v in arcs.items()}
    op = rng.choice(["insert", "new", "remove", "move", "swap", "two_opt", "replace"])
    uns = _unserved(inst, new)
    sorties = [(k, i) for k, v in new.items() for i in range(len(v))]
    if prior is not None and op in ("insert", "new") and uns and rng.random() < gp:
        pick = prior.sample(rng, uns)
        if pick is not None:
            (kind, k, idx, first), v = pick
            if kind == "ext":
                tgt = [s for s in new.get((k, idx), []) if s and s[0] == first] or new.get((k, idx), [])
                if tgt:
                    t = tgt[int(rng.integers(len(tgt)))]
                    t.insert(int(rng.integers(len(t) + 1)), v)
                    return {kk: vv for kk, vv in new.items() if vv}
            else:
                new.setdefault((k, idx), []).append([v])
                return {kk: vv for kk, vv in new.items() if vv}
    if op == "insert" and uns and sorties:
        k, i = sorties[rng.integers(len(sorties))]
        v = uns[rng.integers(len(uns))]
        new[k][i].insert(int(rng.integers(len(new[k][i]) + 1)), v)
    elif op == "new" and uns:
        k = all_k[rng.integers(len(all_k))]
        v = uns[rng.integers(len(uns))]
        new.setdefault(k, []).append([v])
    elif op == "remove" and sorties:
        k, i = sorties[rng.integers(len(sorties))]
        s = new[k][i]
        s.pop(int(rng.integers(len(s))))
        if not s:
            new[k].pop(i)
    elif op in ("move", "swap") and len(sorties) >= 1:
        (k1, i1), (k2, i2) = sorties[rng.integers(len(sorties))], sorties[rng.integers(len(sorties))]
        s1, s2 = new[k1][i1], new[k2][i2]
        if op == "move":
            if s1 is s2 and len(s1) < 2:
                return None
            x = s1.pop(int(rng.integers(len(s1))))
            s2.insert(int(rng.integers(len(s2) + 1)), x)
            if not s1:
                new[k1].pop(i1)
        else:
            a, b = int(rng.integers(len(s1))), int(rng.integers(len(s2)))
            s1[a], s2[b] = s2[b], s1[a]
    elif op == "replace" and uns and sorties:
        k, i = sorties[rng.integers(len(sorties))]
        s = new[k][i]
        s[int(rng.integers(len(s)))] = uns[rng.integers(len(uns))]
    elif op == "two_opt" and sorties:
        k, i = sorties[rng.integers(len(sorties))]
        s = new[k][i]
        if len(s) < 2:
            return None
        a, b = sorted(rng.choice(len(s), 2, replace=False))
        s[a:b + 1] = s[a:b + 1][::-1]
    else:
        return None
    return {k: v for k, v in new.items() if v}


def _decode_move(ctx, routes, arcs):
    rng, P = ctx.rng, ctx.inst.P
    new = mut_route(ctx, routes) if rng.random() < 0.5 else [list(r) for r in routes]
    order = [n for key in sorted(arcs) for s in arcs[key] for n in s]
    op = int(rng.integers(4))
    if op == 0 and len(order) >= 2:
        i, j = rng.choice(len(order), 2, replace=False)
        order[i], order[j] = order[j], order[i]
    elif op == 1 and len(order) >= 2:
        n = order.pop(int(rng.integers(len(order))))
        order.insert(int(rng.integers(len(order) + 1)), n)
    elif op == 2:
        on = set(order)
        off = [n for n in _reach(ctx.inst) if n not in on]
        if off:
            w = np.array([P.score[n] for n in off], dtype=float) + 1e-9
            order.insert(int(rng.integers(len(order) + 1)), int(rng.choice(off, p=w / w.sum())))
    elif order:
        order.pop(int(rng.integers(len(order))))
    sol = rebuild(ctx, new, order)
    if sol is None:
        return None
    return sol.routes, sol.arcs, build_state(P, sol.routes, sol.arcs)


def o4_local_search(ctx, sol, lam, steps=20, enters=None, p_route=0.0):
    P, inst = inst_P(ctx), ctx.inst
    routes, arcs = sol.copy_plan()
    st = build_state(P, routes, arcs)
    if st is None or not st.feasible:
        return [sol]
    G = float(scalarize(P, st.profit, st.energy, lam, ctx.scalar))
    extra = []
    gp = getattr(ctx, "guide_p", 0.0)
    prior = get_prior(ctx, sol, lam) if gp > 0 else None
    for _ in range(steps):
        if p_route > 0 and ctx.rng.random() < p_route:
            mv = _decode_move(ctx, routes, arcs)
            if mv is None:
                continue
            r2, cand, st2 = mv
        else:
            r2, cand = routes, _random_move(inst, routes, arcs, ctx.rng, prior, gp)
            if cand is None:
                continue
            st2 = build_state(P, routes, cand)
        if st2 is None or not st2.feasible:
            continue
        G2 = float(scalarize(P, st2.profit, st2.energy, lam, ctx.scalar))
        dom = (st2.profit >= st.profit and st2.energy <= st.energy
               and (st2.profit > st.profit or st2.energy < st.energy))
        if G2 > G + 1e-12 or dom:
            routes, arcs, G, st = r2, cand, G2, st2
        elif enters is not None:
            s2 = Sol(P, r2, cand, st2)
            if enters(s2):
                extra.append(s2)
    return [Sol(P, routes, arcs, st)] + extra


def inst_P(ctx):
    return ctx.inst.P


class ProbeEnv(Env):

    def __init__(self, *a, **k):
        self.probes = []
        super().__init__(*a, **k)

    def _guide(self, mask):
        g = super()._guide(mask)
        if g is not None and self.stage == 2 and g >= self.n and mask[:self.n].any():
            k, idx = self.arcs[self.ai]
            first = None
            if g == self.n:
                lst = sorted(self.arc_guide.get((k, idx), []), key=lambda s: s[0])
                first = lst[self.m][0] if self.m < len(lst) and lst[self.m] else None
            self.probes.append(("ext" if g == self.n else "new", k, idx, first, self._observe(mask)))
        return g


class Prior:

    def __init__(self, slots, P):
        self.slots, self.P = slots, P
        self.pref = P.max(0) if len(P) else np.zeros(0)

    def sample(self, rng, uns):
        W = self.P[:, uns]
        tot = float(W.sum())
        if not len(self.slots) or tot <= 1e-12:
            return None
        f = int(rng.choice(W.size, p=W.ravel() / tot))
        s, j = divmod(f, len(uns))
        return self.slots[s], uns[j]


@torch.no_grad()
def get_prior(ctx, sol, lam):
    key = (sol.sig, round(float(lam[0]), 2))
    cache = ctx.prior_cache
    if key in cache:
        return cache[key]
    if len(cache) > 4000:
        cache.clear()
    inst = ctx.inst
    guide = {kk: [list(s) for s in v] for kk, v in sol.arcs.items()}
    for kk in all_arcs(sol.routes):
        guide.setdefault(kk, [])
    e = ProbeEnv(inst, lam, aug=0, route_guide=sol.routes, arc_guide=guide, guide_free=False)
    pr = None
    if e.probes:
        P = []
        for s in range(0, len(e.probes), 1024):
            obs = [p[4] for p in e.probes[s:s + 1024]]
            logp, _ = ctx.policy(ctx.enc, collate(obs))
            q = logp[:, :inst.n].exp()
            P.append((q / q.sum(1, keepdim=True).clamp_min(1e-12)).cpu().numpy())
        pr = Prior([(p[0], p[1], p[2], p[3]) for p in e.probes], np.concatenate(P))
    cache[key] = pr
    return pr


def state_to_sol(P, st):
    arcs = {(k, idx): [list(s["seq"]) for s in lst] for k in range(P.num_trucks)
            for idx, lst in enumerate(st.sorties[k]) if lst}
    return Sol(P, st.routes, arcs, st)


def polish(st):
    lm.improve_orders(st)
    lm.reposition(st)
    st.refresh()
    return st


def polish_sols(ctx, sols):
    P = ctx.inst.P
    out = []
    for s in sols:
        if not s.feasible:
            out.append(s)
            continue
        st = build_state(P, s.routes, s.arcs)
        if st is None:
            out.append(s)
            continue
        e0 = st.energy
        polish(st)
        if st.feasible and st.energy < e0 - 1e-9:
            n = state_to_sol(P, st)
            n.lam, n.op = s.lam, s.op
            out.append(n)
        else:
            out.append(s)
    return out


def _unserved_st(P, st, reach):
    return [n for n in reach if n not in st.served]


def _best_add(st, cands):
    P = st.P
    best, best_r = None, -1.0
    for n in cands:
        ins = lm.best_insert(st, n)
        new = lm.best_new_sortie(st, n)
        opts = [o for o in (ins, new) if o is not None]
        if not opts:
            continue
        o = min(opts, key=lambda x: x[0])
        r = P.profit[n] / max(o[0], 1e-6)
        if r > best_r:
            best_r, best = r, (n, o is ins and ins is not None, o)
    return best


def _apply_add(st, choice):
    n, is_ins, o = choice
    if is_ins:
        lm.apply_insert(st, n, o)
    else:
        _, k, idx, s, F, E, Ef, Es = o
        st.attach(k, idx, s, F, E, Ef, Es)


def _best_drop(st):
    P = st.P
    best, best_r = None, np.inf
    for k, idx, s in st.all_sorties():
        a, b, tg = st.nl[k][idx], st.nl[k][idx + 1], st.tG[k][idx]
        seq = s["seq"]
        for j, n in enumerate(seq):
            rest = seq[:j] + seq[j + 1:]
            if rest:
                _, E, _, _ = sortie_metrics(P, rest, a, b, tg)
                if E > P.theta + 1e-9:
                    lost, save = sum(P.profit[x] for x in seq), s["E"]
                else:
                    lost, save = P.profit[n], s["E"] - E
            else:
                lost, save = P.profit[n], s["E"]
            if save <= 1e-9:
                continue
            r = lost / save
            if r < best_r:
                best_r, best = r, n
    return best


def o5_pareto_ladder(ctx, parents, steps=3, n_cand=12):
    P, inst, rng = ctx.inst.P, ctx.inst, ctx.rng
    reach = [int(v) for v, ok in zip(inst.info, inst.reach_info) if ok]
    out = []
    gp = getattr(ctx, "guide_p", 0.0)
    for par in parents:
        st = build_state(P, par.routes, par.arcs)
        if st is None or not st.feasible:
            continue
        prior = get_prior(ctx, par, par.lam if par.lam is not None else (0.5, 0.5)) if gp > 0 else None
        polish(st)
        base = state_to_sol(P, st)
        out.append(base)
        up = st.copy()
        for _ in range(steps):
            uns = _unserved_st(P, up, reach)
            if not uns:
                break
            if len(uns) > n_cand:
                w = np.array([P.profit[n] for n in uns], dtype=float) + 1e-6
                if prior is not None and rng.random() < gp:
                    h = n_cand // 2
                    a = [int(x) for x in rng.choice(uns, n_cand - h, replace=False, p=w / w.sum())]
                    rest = [u for u in uns if u not in set(a)]
                    wp = prior.pref[rest] + 1e-6
                    b = [int(x) for x in rng.choice(rest, min(h, len(rest)), replace=False, p=wp / wp.sum())]
                    uns = a + b
                else:
                    uns = [int(x) for x in rng.choice(uns, n_cand, replace=False, p=w / w.sum())]
            ch = _best_add(up, uns)
            if ch is None:
                break
            _apply_add(up, ch)
            up.refresh()
            lm.improve_orders(up)
            up.refresh()
            if not up.feasible:
                break
            out.append(state_to_sol(P, up))
        dn = st.copy()
        for _ in range(steps):
            n = _best_drop(dn)
            if n is None:
                break
            lm.remove_nodes(dn, [n])
            if not dn.served:
                break
            out.append(state_to_sol(P, dn))
    return out


def _reach(inst):
    return [int(v) for v, ok in zip(inst.info, inst.reach_info) if ok]


def rebuild(ctx, routes, nodes):
    P = ctx.inst.P
    routes = [lm.route_2opt(P, r) for r in routes]
    st = State(P, routes)
    if not st.feasible:
        return None
    failed = [n for n in nodes if not lm.insert_node(st, n)]
    polish(st)
    if failed:
        added = False
        for n in failed:
            added |= lm.insert_node(st, n)
        if added:
            polish(st)
    st.refresh()
    if not st.feasible:
        return None
    return state_to_sol(P, st)


def _sweep_routes(ctx):
    P, rng = ctx.inst.P, ctx.rng
    depot = P.nodes[0].coord
    off = rng.uniform(0, 2 * math.pi)
    roads = sorted(P.road_ids, key=lambda i: (math.atan2(P.nodes[i].coord[1] - depot[1],
                                                         P.nodes[i].coord[0] - depot[0]) + off) % (2 * math.pi))
    K = P.num_trucks
    bounds = [0] + [round(len(roads) * (j + 1) / K) for j in range(K - 1)] + [len(roads)]
    out = []
    for j in range(K):
        nodes, cur, r = list(roads[bounds[j]:bounds[j + 1]]), 0, []
        while nodes:
            nxt = min(nodes, key=lambda x: P.truck_dist[cur][x])
            r.append(nxt)
            nodes.remove(nxt)
            cur = nxt
        out.append(r)
    return out


def _random_routes(ctx):
    P, rng = ctx.inst.P, ctx.rng
    routes = [[] for _ in range(P.num_trucks)]
    for v in rng.permutation(P.road_ids):
        routes[int(rng.integers(P.num_trucks))].append(int(v))
    return routes


def heuristic_init(ctx, n, greedy_ratio=0.5):
    P, rng = ctx.inst.P, ctx.rng
    reach = _reach(ctx.inst)
    out = []
    for i in range(n):
        q = (i + rng.random()) / n
        m = int(round(q * len(reach)))
        if rng.random() < greedy_ratio:
            routes = _sweep_routes(ctx)
            sc = np.array([P.score[v] for v in reach]) * rng.uniform(0.7, 1.3, len(reach))
            nodes = [reach[j] for j in np.argsort(-sc)[:m]]
        else:
            routes = repair_routes(ctx.inst, _random_routes(ctx)) or _sweep_routes(ctx)
            nodes = [int(v) for v in rng.permutation(reach)[:m]]
        s = rebuild(ctx, routes, nodes)
        if s is not None:
            s.op = "init_h"
            out.append(s)
    return out
