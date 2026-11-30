"""Toán tử biến đổi của KL-NSGA-II-RL (Mục 6.3).

    O1  lấy mẫu chính sách pi_theta(. | I, lambda)                      - khám phá toàn cục
    O2  phá-xây có hướng dẫn: giữ Pha A, xóa sortie trên rho cung, giải mã lại Pha B
        (teacher forcing cho phần giữ, lấy mẫu từ pi_theta cho phần xóa)  - khai thác cục bộ có học
    O3  lai ghép lộ trình: OX trên giant tour -> tách theo xe (sửa nếu vi phạm T) -> Pha B bằng pi_theta,
        giữ sortie của các cung còn tồn tại                              - kết hợp cấu trúc xe
    O4  tìm kiếm cục bộ trên sortie (chèn / xóa / chuyển / hoán đổi / 2-opt) kiểm khả thi bằng simulator
    O5  thang Pareto (Pareto ladder): đánh bóng cha rồi đi dọc mặt Pareto bằng chuỗi chèn tham lam
        (tăng f1 với chi phí năng lượng biên nhỏ nhất) và chuỗi xóa tham lam (giảm f2 với tổn thất f1 nhỏ nhất);
        mọi bước trung gian đều là con -> lấp các khoảng trống của mặt Pareto chỉ trong một lần gọi

    O6  GA kiểu NSGA-II của moo (moo/operators.py: crossover + mutation, moo/local_move.py: decode), làm trực tiếp
        trên kiểu gen (lộ trình xe, danh sách nút phục vụ theo thứ tự ưu tiên) thay cho random-key:
          chọn cha  : cặp ngẫu nhiên trong quần thể (như Population.gen_offspring)
          lai ghép  : (xác suất ga_cx) tập nút uniform giữa hai cha (pa ~ U(0.2, 0.8), thứ tự ưu tiên theo vị trí tương
                      đối trong cha); lộ trình 50% giữ nguyên của cha, 50% lai OX trên giant tour (sửa nếu vượt T)
          đột biến  : (xác suất ga_mut, mỗi con) add / drop (1..3 nút, theo giá trị/năng lượng) / swap bật-tắt /
                      route (hoán đổi, chuyển xe, đảo đoạn) / nhiễu nhỏ (tương ứng polynomial mutation)
          giải mã   : như bộ giải mã moo - 2-opt lộ trình, chèn tham lam theo thứ tự ưu tiên, đánh bóng, chèn lần 2
    heuristic_init: khởi tạo như moo init_population - sweep quanh kho + láng giềng gần nhất (50%) hoặc ngẫu nhiên,
        tỉ lệ bật nút trải đều [0, 1] (nút có giá trị/năng lượng cao trước, có nhiễu) -> bổ sung cho quần thể đầu

polish(st): cải thiện tất định một lời giải mà không đổi tập nút phục vụ - tối ưu thứ tự bay từng sortie
    (2-opt / or-opt) và chuyển sortie sang cung rẻ hơn, rồi chèn lại nút nếu còn chỗ miễn phí năng lượng.
    Áp cho con của O1-O3 (tham số polish) -> mạng chỉ cần chọn đúng tập nút / cấu trúc, phần tinh chỉnh
    năng lượng do đánh bóng đảm nhận (và con đã đánh bóng được đưa lại cho mạng học bắt chước).

Mọi hàm nhận `ctx` (Ctx) và trả về danh sách Sol.
"""

import math

import numpy as np

from .environment import Env, run_batch
from .utils import Sol, State, build_state, route_time, scalarize, sortie_metrics

import local_move as lm  # moo/local_move.py: thao tác State (chèn / xóa / tối ưu thứ tự bay) - sau .utils (sys.path)

OPS = ("O1", "O2", "O3", "O4", "O5", "O6")


class Ctx:
    """Ngữ cảnh một instance: policy, encoder cache, RNG, tập lambda."""

    def __init__(self, inst, policy, enc, rng, Lam, n_aug=8, scalar="tcheby"):
        self.inst, self.policy, self.enc, self.rng, self.Lam = inst, policy, enc, rng, Lam
        self.n_aug, self.scalar = n_aug, scalar
        self._aug = 0

    def next_aug(self):
        self._aug = (self._aug + 1) % self.n_aug
        return self._aug

    def decode(self, specs, greedy=False):
        """specs: list dict(lam, route_guide, arc_guide, guide_free, blocked). Trả (list Sol, list Env)."""
        envs = [Env(self.inst, s["lam"], s.get("route_guide"), s.get("arc_guide"), s.get("guide_free", True),
                    s.get("blocked"), aug=self.next_aug()) for s in specs]
        run_batch(self.policy, self.enc, envs, greedy=greedy)
        return [e.solution() for e in envs], envs

    def random_lam(self):
        return self.Lam[self.rng.integers(len(self.Lam))]


# --------------------------------------------------------------------- O1
def o1_sample(ctx, lams, greedy=False):
    sols, _ = ctx.decode([{"lam": l} for l in lams], greedy=greedy)
    return sols


# --------------------------------------------------------------------- O2
def all_arcs(routes):
    return [(k, idx) for k, r in enumerate(routes) for idx in range(len(r) + 1)]


def o2_destroy_rebuild(ctx, parents, lams, rho):
    specs = []
    for par, lam in zip(parents, lams):
        arcs = all_arcs(par.routes)
        n_del = min(len(arcs), max(1, int(round(rho * len(arcs)))))
        gone = {arcs[i] for i in ctx.rng.choice(len(arcs), n_del, replace=False)}
        guide, blocked = {}, []
        for key in arcs:
            if key in gone:
                continue
            guide[key] = par.arcs.get(key, [])
            for s in guide[key]:
                blocked += s
        specs.append({"lam": lam, "route_guide": par.routes, "arc_guide": guide, "guide_free": True,
                      "blocked": blocked})
    sols, _ = ctx.decode(specs)
    return sols


# --------------------------------------------------------------------- O3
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
    """Chuyển nút từ xe quá T sang xe khác (chèn rẻ nhất). Trả None nếu không sửa được."""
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
    inst = ctx.inst
    K = inst.K
    specs = []
    for (p1, p2), lam in zip(pairs, lams):
        child = repair_routes(inst, _split(_ox(_giant(p1.routes), _giant(p2.routes), ctx.rng), K))
        if child is None:
            child = [list(r) for r in p1.routes]
        cmap = {}
        for k, r in enumerate(child):
            nl = [0] + r + [inst.end]
            for idx in range(len(nl) - 1):
                cmap.setdefault((nl[idx], nl[idx + 1]), []).append((k, idx))
        guide, used, cnt = {}, set(), [0] * K
        for par in (p1, p2):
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
        specs.append({"lam": lam, "route_guide": child, "arc_guide": guide, "guide_free": True,
                      "blocked": list(used)})
    sols, _ = ctx.decode(specs)
    return sols


# --------------------------------------------------------------------- O4
def _unserved(inst, arcs):
    srv = {x for v in arcs.values() for s in v for x in s}
    return [int(v) for v, ok in zip(inst.info, inst.reach_info) if ok and int(v) not in srv]


def _random_move(inst, routes, arcs, rng):
    keys = list(arcs.keys())
    all_k = all_arcs(routes)
    new = {k: [list(s) for s in v] for k, v in arcs.items()}
    op = rng.choice(["insert", "new", "remove", "move", "swap", "two_opt"])
    uns = _unserved(inst, new)
    sorties = [(k, i) for k, v in new.items() for i in range(len(v))]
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


def o4_local_search(ctx, sol, lam, steps=20):
    P, inst = inst_P(ctx), ctx.inst
    routes, arcs = sol.copy_plan()
    st = build_state(P, routes, arcs)
    if st is None or not st.feasible:
        return sol
    G = float(scalarize(P, st.profit, st.energy, lam, ctx.scalar))
    for _ in range(steps):
        cand = _random_move(inst, routes, arcs, ctx.rng)
        if cand is None:
            continue
        st2 = build_state(P, routes, cand)
        if st2 is None or not st2.feasible:
            continue
        G2 = float(scalarize(P, st2.profit, st2.energy, lam, ctx.scalar))
        if G2 > G + 1e-12:
            arcs, G, st = cand, G2, st2
    return Sol(P, routes, arcs, st)


def inst_P(ctx):
    return ctx.inst.P


# --------------------------------------------------------------------- đánh bóng + O5
def state_to_sol(P, st):
    arcs = {(k, idx): [list(s["seq"]) for s in lst] for k in range(P.num_trucks)
            for idx, lst in enumerate(st.sorties[k]) if lst}
    return Sol(P, st.routes, arcs, st)


def polish(st):
    """Giảm năng lượng giữ nguyên tập nút phục vụ (thứ tự bay + đổi cung). Sửa st tại chỗ."""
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
    """Nút chưa phục vụ có tỉ lệ profit / (chi phí năng lượng biên) lớn nhất. Trả (n, ins_opt, new_opt) | None."""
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
    """Nút đang phục vụ mà xóa đi tốn ít profit nhất trên mỗi đơn vị năng lượng tiết kiệm."""
    P = st.P
    best, best_r = None, np.inf
    for k, idx, s in st.all_sorties():
        a, b, tg = st.nl[k][idx], st.nl[k][idx + 1], st.tG[k][idx]
        seq = s["seq"]
        for j, n in enumerate(seq):
            rest = seq[:j] + seq[j + 1:]
            if rest:
                _, E, _, _ = sortie_metrics(P, rest, a, b, tg)
                if E > P.theta + 1e-9:                     # lơ lửng lâu hơn -> mất cả sortie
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
    """Mỗi cha -> [cha đã đánh bóng] + tối đa `steps` con chèn dần + tối đa `steps` con xóa dần."""
    P, inst, rng = ctx.inst.P, ctx.inst, ctx.rng
    reach = [int(v) for v, ok in zip(inst.info, inst.reach_info) if ok]
    out = []
    for par in parents:
        st = build_state(P, par.routes, par.arcs)
        if st is None or not st.feasible:
            continue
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


# --------------------------------------------------------------------- O6: GA kiểu NSGA-II của moo
GA_MUT_PROBS = {"add": 0.25, "drop": 0.25, "swap": 0.2, "route": 0.15, "poly": 0.15}   # = moo MUTATION_PROBS
GA_MAX_STEP = 3                                                                          # = moo MAX_STEP


def _reach(inst):
    return [int(v) for v, ok in zip(inst.info, inst.reach_info) if ok]


def genotype(sol):
    """Sol -> (lộ trình, danh sách nút phục vụ theo thứ tự ưu tiên = thứ tự xuất hiện trong lời giải)."""
    order = [n for key in sorted(sol.arcs) for s in sol.arcs[key] for n in s]
    return [list(r) for r in sol.routes], order


def rebuild(ctx, routes, nodes):
    """Giải mã kiểu gen như bộ giải mã moo: 2-opt lộ trình -> chèn tham lam theo thứ tự ưu tiên -> đánh bóng
    (thứ tự bay + đổi cung) -> chèn lần 2 các nút chưa chèn được. Trả Sol khả thi hoặc None."""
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


def _ga_routes(ctx, r1, r2):
    """Lộ trình con: 50% giữ nguyên của cha (khối khóa đường), 50% lai OX trên giant tour (sửa nếu vượt T)."""
    if ctx.rng.random() < 0.5:
        return [list(r) for r in r1]
    child = repair_routes(ctx.inst, _split(_ox(_giant(r1), _giant(r2), ctx.rng), ctx.inst.K))
    return child if child is not None else [list(r) for r in r1]


def ga_crossover(ctx, g1, g2):
    """Lai ghép uniform tập nút (pa ~ U(0.2, 0.8)) + lộ trình; thứ tự ưu tiên = vị trí tương đối trong cha."""
    rng = ctx.rng
    (r1, o1), (r2, o2) = g1, g2
    pa = rng.uniform(0.2, 0.8)
    rank1 = {n: (i + 0.5) / len(o1) for i, n in enumerate(o1)}
    rank2 = {n: (i + 0.5) / len(o2) for i, n in enumerate(o2)}
    pool = sorted(set(o1) | set(o2))
    mask = dict(zip(pool, rng.random(len(pool)) < pa))
    a = {n: rank1[n] for n in o1 if mask[n]}
    a.update({n: rank2[n] for n in o2 if not mask[n] and n not in a})
    b = {n: rank2[n] for n in o2 if mask[n]}
    b.update({n: rank1[n] for n in o1 if not mask[n] and n not in b})
    c1 = (_ga_routes(ctx, r1, r2), sorted(a, key=a.get))
    c2 = (_ga_routes(ctx, r2, r1), sorted(b, key=b.get))
    return c1, c2


def _pick(rng, items, weights, m):
    """Chọn m phần tử không lặp, xác suất tỉ lệ với weights (như moo local_move._pick)."""
    if not items:
        return []
    m = min(m, len(items))
    w = np.asarray(weights, dtype=float) + 1e-12
    return [items[i] for i in np.atleast_1d(rng.choice(len(items), size=m, replace=False, p=w / w.sum()))]


def _mut_route(ctx, routes):
    """Hoán đổi hai nút đường / chuyển một nút sang vị trí bất kỳ của một xe bất kỳ / đảo một đoạn (2-opt)."""
    rng, K = ctx.rng, ctx.inst.K
    routes = [list(r) for r in routes]
    pos = [(k, i) for k, r in enumerate(routes) for i in range(len(r))]
    if not pos:
        return routes
    op = int(rng.integers(3))
    if op == 0 and len(pos) >= 2:
        (k1, i1), (k2, i2) = [pos[j] for j in rng.choice(len(pos), 2, replace=False)]
        routes[k1][i1], routes[k2][i2] = routes[k2][i2], routes[k1][i1]
    elif op == 1:
        k1, i1 = pos[int(rng.integers(len(pos)))]
        v = routes[k1].pop(i1)
        k2 = int(rng.integers(K))
        routes[k2].insert(int(rng.integers(len(routes[k2]) + 1)), v)
    else:
        cand = [r for r in routes if len(r) >= 2]
        if cand:
            r = cand[int(rng.integers(len(cand)))]
            i, j = sorted(rng.choice(len(r), 2, replace=False))
            r[i:j + 1] = r[i:j + 1][::-1]
    fixed = repair_routes(ctx.inst, routes)
    return fixed if fixed is not None else routes


def ga_mutation(ctx, g):
    """Đột biến kiểu moo trên kiểu gen: add / drop / swap / route / poly (nhiễu nhỏ)."""
    rng, P = ctx.rng, ctx.inst.P
    routes, order = [list(r) for r in g[0]], list(g[1])
    r = rng.random() * sum(GA_MUT_PROBS.values())
    m = int(rng.integers(1, GA_MAX_STEP + 1))
    acc, name = 0.0, "poly"
    for name, p in GA_MUT_PROBS.items():
        acc += p
        if r < acc:
            break
    reach = _reach(ctx.inst)
    on = set(order)
    off = [n for n in reach if n not in on]
    if name == "add":            # bật m nút (ưu tiên giá trị/năng lượng cao), vị trí ưu tiên ngẫu nhiên
        for n in _pick(rng, off, [P.score[n] for n in off], m):
            order.insert(int(rng.integers(len(order) + 1)), n)
    elif name == "drop":         # tắt m nút (ưu tiên giá trị/năng lượng thấp)
        drop = set(_pick(rng, order, [1.0 / (P.score[n] + 1e-6) for n in order], m))
        order = [n for n in order if n not in drop]
    elif name == "swap":         # m lần: 70% đổi một nút bật lấy một nút tắt, 30% đổi ưu tiên hai nút
        for _ in range(m):
            on = set(order)
            off = [n for n in reach if n not in on]
            if order and off and rng.random() < 0.7:
                order[int(rng.integers(len(order)))] = off[int(rng.integers(len(off)))]
            elif len(order) >= 2:
                i, j = rng.choice(len(order), 2, replace=False)
                order[i], order[j] = order[j], order[i]
    elif name == "route":
        routes = _mut_route(ctx, routes)
    else:                        # poly: mỗi gen đổi với xác suất 1/n_var, bước nhỏ
        nr = sum(len(x) for x in routes)
        nv = nr + P.num_info
        for _ in range(int(rng.binomial(nv, 1.0 / max(1, nv)))):
            if rng.random() < nr / nv:                         # gen đường: đổi chỗ với nút kề
                k = int(rng.integers(len(routes)))
                if len(routes[k]) >= 2:
                    i = int(rng.integers(len(routes[k]) - 1))
                    routes[k][i], routes[k][i + 1] = routes[k][i + 1], routes[k][i]
            elif order and (rng.random() < 0.5 or not off):    # gen thông tin: dịch ưu tiên vài bậc
                i = int(rng.integers(len(order)))
                n = order.pop(i)
                order.insert(int(np.clip(i + rng.integers(-3, 4), 0, len(order))), n)
            elif off:                                          # gen thông tin gần 0 đổi dấu: bật một nút tắt
                order.insert(int(rng.integers(len(order) + 1)), off.pop(int(rng.integers(len(off)))))
        fixed = repair_routes(ctx.inst, routes)
        routes = fixed if fixed is not None else routes
    return routes, order


def o6_ga(ctx, pop, n, cx_rate=0.9, mut_rate=0.3):
    """n con theo NSGA-II của moo: cặp cha ngẫu nhiên -> lai ghép (cx_rate) -> đột biến (mut_rate) -> giải mã."""
    rng = ctx.rng
    kids = []
    if len(pop) < 2:
        return kids
    for _ in range(int(math.ceil(n / 2))):
        i, j = rng.choice(len(pop), 2, replace=False)
        g1, g2 = genotype(pop[i]), genotype(pop[j])
        if rng.random() < cx_rate:
            g1, g2 = ga_crossover(ctx, g1, g2)
        if rng.random() < mut_rate:
            g1, g2 = ga_mutation(ctx, g1), ga_mutation(ctx, g2)
        for lam, g in ((pop[i].lam, g1), (pop[j].lam, g2)):
            s = rebuild(ctx, *g)
            if s is not None:
                s.lam = lam
                kids.append(s)
    return kids[:n]


# --------------------------------------------------------------------- khởi tạo heuristic (như moo init_population)
def _sweep_routes(ctx):
    """Chia nút đường cho K xe theo góc quét quanh kho (góc bắt đầu ngẫu nhiên), mỗi xe đi láng giềng gần nhất."""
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
    """n lời giải: tỉ lệ bật nút trải đều trong [0, 1]; greedy_ratio dùng sweep + NN và nút giá trị/năng lượng cao
    trước (nhân nhiễu U(0.7, 1.3)), còn lại lộ trình + tập nút ngẫu nhiên."""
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
