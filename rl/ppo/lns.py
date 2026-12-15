"""O6 - phá-xây lân cận lớn (LNS) trên tập sortie, lộ trình xe cố định trong một chuỗi.

Mỗi vòng: gỡ một nhóm nút (ngẫu nhiên / gần nhau / cả sortie / cả cung / kém giá trị) rồi chèn tham lam lại theo lambda.
Chi phí chèn MỌI nút vào MỌI vị trí (kể cả sortie mới) được tính vector hóa bằng numpy và lưu theo từng cung,
chỉ cung vừa đổi phải tính lại. Chi phí gồm giá thời gian mu ngẫu nhiên: khi khung T là ràng buộc chặt (vd L/N100),
mu > 0 ưu tiên các cách chèn không kéo dài hành trình xe.
Mọi trạng thái trung gian khả thi không bị archive trội đều được trả về làm con.
"""

from bisect import bisect_left

import numpy as np

from .common import EPS, sortie_metrics
from .sol import Sol, build_state

import local_move as lm


class Front:
    """Bậc thang Pareto (cực tiểu o1, o2) để hỏi 'có bị trội không' trong O(log n)."""

    def __init__(self, F):
        self.x, self.y = [], []
        for o1, o2 in sorted((float(a), float(b)) for a, b in F):
            if not self.y or o2 < self.y[-1]:
                self.x.append(o1)
                self.y.append(o2)

    def enters(self, o1, o2):
        i = bisect_left(self.x, o1)
        if i < len(self.x) and self.x[i] == o1 and self.y[i] <= o2 + 1e-12:
            return False
        return i == 0 or self.y[i - 1] > o2 + 1e-12

    def add(self, o1, o2):
        i = bisect_left(self.x, o1)
        j = i
        while j < len(self.x) and self.y[j] >= o2:
            j += 1
        self.x[i:j], self.y[i:j] = [o1], [o2]


class Tables:
    """Ma trận của instance, cột = các nút thông tin với tới được (dùng chung cho mọi chuỗi)."""

    def __init__(self, inst):
        P = inst.P
        self.P = P
        self.nodes = np.array(P.reach_info, dtype=int)
        self.col = {int(n): j for j, n in enumerate(self.nodes)}
        self.ut, self.ee = inst.ut[:, self.nodes], inst.ee[:, self.nodes]       # đối xứng: [nút, cột]
        self.UT, self.EE = inst.ut, inst.ee
        self.sv = inst.sv[self.nodes]
        self.pr = inst.profit[self.nodes]
        self.near = np.argsort(inst.ut[np.ix_(self.nodes, self.nodes)], axis=1, kind="stable")


class Plan:
    """Lời giải với lộ trình cố định. arcs[g] = list [seq, F, Ef, Es, E]."""

    def __init__(self, tb, routes):
        P = tb.P
        self.tb, self.P, self.routes = tb, P, [list(r) for r in routes]
        self.A, self.B, self.TG, self.K, self.key = [], [], [], [], []
        for k, r in enumerate(self.routes):
            nl = [0] + self.routes[k] + [P.end]
            for i in range(len(nl) - 1):
                self.A.append(nl[i])
                self.B.append(nl[i + 1])
                self.TG.append(P.truck_time[nl[i]][nl[i + 1]])
                self.K.append(k)
                self.key.append((k, i))
        n = len(self.A)
        self.arcs = [[] for _ in range(n)]
        self.dur = list(self.TG)
        self.used = [0.0] * P.num_trucks
        for g in range(n):
            self.used[self.K[g]] += self.TG[g]
        self.cnt = [0] * P.num_trucks
        self.free = np.ones(len(tb.nodes), bool)
        self.profit, self.energy = 0.0, 0.0
        self.blk = [None] * n

    @staticmethod
    def of(tb, routes, arcs):
        p = Plan(tb, routes)
        pos = {key: g for g, key in enumerate(p.key)}
        for key, seqs in arcs.items():
            g = pos[key]
            p.arcs[g] = [p._met(list(s), g) for s in seqs]
            for s in seqs:
                for x in s:
                    p.free[tb.col[x]] = False
            p._upd(g)
        p.profit = float(tb.pr[~p.free].sum())
        p.energy = sum(s[4] for a in p.arcs for s in a)
        return p

    def copy(self):
        q = Plan.__new__(Plan)
        q.tb, q.P, q.routes = self.tb, self.P, self.routes
        q.A, q.B, q.TG, q.K, q.key = self.A, self.B, self.TG, self.K, self.key
        q.arcs = [list(a) for a in self.arcs]          # các sortie là bất biến (luôn thay bằng list mới)
        q.dur, q.used, q.cnt = list(self.dur), list(self.used), list(self.cnt)
        q.free = self.free.copy()
        q.profit, q.energy = self.profit, self.energy
        q.blk = list(self.blk)
        return q

    def _met(self, seq, g):
        F, E, Ef, Es = sortie_metrics(self.P, seq, self.A[g], self.B[g], self.TG[g])
        return [seq, F, Ef, Es, E]

    def _upd(self, g):
        k = self.K[g]
        d = max([self.TG[g]] + [s[1] for s in self.arcs[g]])
        self.used[k] += d - self.dur[g]
        self.dur[g] = d
        self.cnt[k] = sum(len(self.arcs[h]) for h in range(len(self.arcs)) if self.K[h] == k)
        self.blk[g] = None

    # ------------------------------------------------------------------ bảng chi phí chèn của một cung
    def _block(self, g):
        tb, P = self.tb, self.P
        a, b, tg, lst = self.A[g], self.B[g], self.TG[g], self.arcs[g]
        p, q, F, Ef, Es, E, oth, ref = [], [], [], [], [], [], [], []
        for si, (seq, f, ef, es, e) in enumerate(lst):
            o = max([tg] + [s[1] for sj, s in enumerate(lst) if sj != si])
            prev = a
            for pos, nx in enumerate(seq + [b]):
                p.append(prev)
                q.append(nx)
                F.append(f)
                Ef.append(ef)
                Es.append(es)
                E.append(e)
                oth.append(o)
                ref.append((g, si, pos))
                prev = nx
        new = len(lst) < P.R[self.K[g]]
        if new:                                         # sortie mới a -> n -> b
            p.append(a)
            q.append(b)
            F.append(tb.UT[a, b])
            Ef.append(tb.EE[a, b])
            Es.append(0.0)
            E.append(0.0)
            oth.append(max([tg] + [s[1] for s in lst]))
            ref.append((g, -1, 0))
        if not p:
            return None
        c = lambda v: np.array(v)[:, None]
        nF = c(F) - tb.UT[p, q][:, None] + tb.ut[p] + tb.ut[q] + tb.sv
        nE = (c(Ef) - tb.EE[p, q][:, None] + tb.ee[p] + tb.ee[q] + c(Es) + P.p_srv * tb.sv
              + P.p_hover * np.maximum(0.0, tg - nF))
        dE = np.where(nE <= P.theta + EPS, nE - c(E), np.inf)
        dT = np.maximum(0.0, np.maximum(nF, c(oth)) - self.dur[g])
        isnew = np.zeros(len(p), bool)
        isnew[-1] = new
        return dE, dT, ref, isnew, np.full(len(p), self.K[g])

    # ------------------------------------------------------------------ xây lại
    def fill(self, w, mu, rng, noise, ratio, visit):
        """Chèn tham lam tới khi không còn nút có lợi theo w. visit(self) được gọi sau mỗi lần chèn."""
        tb, P = self.tb, self.P
        N = len(tb.nodes)
        val = w[0] * tb.pr / P.f1_ref
        ce = w[1] / P.f2_ref
        nz = np.exp(noise * rng.standard_normal(N)) if noise > 0 else 1.0
        col = np.arange(N)
        touched = set()
        while self.free.any():
            for g in range(len(self.arcs)):
                if self.blk[g] is None:
                    self.blk[g] = self._block(g) or ()
            bl = [b for b in self.blk if b]
            if not bl:
                break
            dE = np.concatenate([b[0] for b in bl])
            dT = np.concatenate([b[1] for b in bl])
            isnew = np.concatenate([b[3] for b in bl])
            kk = np.concatenate([b[4] for b in bl])
            slack = np.array([P.T - u for u in self.used])[kk][:, None]
            cost = np.where((dT <= EPS) | (dT <= slack), dE + mu * dT, np.inf)
            full = np.array([c >= cp for c, cp in zip(self.cnt, P.cap)])[kk] & isnew
            if full.any():
                cost[full] = np.inf
            row = cost.argmin(0)
            cb, eb = cost[row, col], dE[row, col]
            ok = self.free & np.isfinite(cb)
            ok[ok] = (val[ok] - ce * eb[ok]) > 1e-12
            if not ok.any():
                break
            if ratio:
                sc = tb.pr / np.maximum(cb, 1e-3) * nz
            else:
                sc = val * nz - ce * np.where(ok, cb, 0.0)
            j = int(np.where(ok, sc, -np.inf).argmax())
            r = int(row[j])
            for b in bl:
                if r < len(b[2]):
                    g, si, pos = b[2][r]
                    break
                r -= len(b[2])
            n = int(tb.nodes[j])
            if si < 0:
                s = self._met([n], g)
                self.arcs[g] = self.arcs[g] + [s]
                self.energy += s[4]
            else:
                old = self.arcs[g][si]
                s = self._met(old[0][:pos] + [n] + old[0][pos:], g)
                lst = list(self.arcs[g])
                lst[si] = s
                self.arcs[g] = lst
                self.energy += s[4] - old[4]
            self.free[j] = False
            self.profit += float(tb.pr[j])
            self._upd(g)
            touched.add(g)
            visit(self)
        return touched

    # ------------------------------------------------------------------ phá
    def remove(self, cols):
        tb, P = self.tb, self.P
        out = {int(tb.nodes[j]) for j in cols}
        touched = set()
        for g, lst in enumerate(self.arcs):
            if not any(x in out for s in lst for x in s[0]):
                continue
            new = []
            for s in lst:
                if not any(x in out for x in s[0]):
                    new.append(s)
                    continue
                seq = [x for x in s[0] if x not in out]
                self.energy -= s[4]
                t = self._met(seq, g) if seq else None
                if t is not None and t[4] <= P.theta + EPS:
                    new.append(t)
                    self.energy += t[4]
                    seq = []
                for x in s[0]:
                    if x in out or x in seq:            # seq còn lại: sortie bị bỏ vì lơ lửng quá pin
                        self.free[tb.col[x]] = True
                        self.profit -= float(tb.pr[tb.col[x]])
            self.arcs[g] = new
            self._upd(g)
            touched.add(g)
        return touched

    def reorder(self, gs):
        """Tối ưu thứ tự bay của các sortie trên những cung vừa đổi (có nhớ đệm trong moo/local_move.py)."""
        for g in gs:
            new, ch = [], False
            for s in self.arcs[g]:
                seq = lm.opt_order(self.P, s[0], self.A[g], self.B[g], self.TG[g])
                if seq != s[0]:
                    t = self._met(seq, g)
                    if t[4] <= self.P.theta + EPS and (t[4] < s[4] - 1e-9 or t[1] < s[1] - 1e-12) \
                            and t[4] <= s[4] + 1e-9:
                        self.energy += t[4] - s[4]
                        s, ch = t, True
                new.append(s)
            if ch:
                self.arcs[g] = new
                self._upd(g)

    def to_arcs(self):
        return {self.key[g]: [list(s[0]) for s in lst] for g, lst in enumerate(self.arcs) if lst}


def _destroy_cols(pl, rng, frac):
    tb = pl.tb
    srv = np.flatnonzero(~pl.free)
    if not len(srv):
        return srv
    m = int(rng.integers(1, max(3, min(25, int(frac * len(srv)) + 1)) + 1))
    u = rng.random()
    if u < 0.25:
        return rng.permutation(srv)[:m]
    if u < 0.55:                                        # nhóm nút gần nhau quanh một nút bất kỳ
        near = tb.near[int(rng.integers(len(tb.nodes)))]
        return near[~pl.free[near]][:m]
    act = [g for g, l in enumerate(pl.arcs) if l]
    if u < 0.80:                                        # cả sortie (1 hoặc 2)
        cand = [s for g in act for s in pl.arcs[g]]
        pick = rng.permutation(len(cand))[:int(rng.integers(1, 3))]
        return np.array([tb.col[x] for i in pick for x in cand[i][0]])
    if u < 0.92:                                        # cả cung
        g = act[int(rng.integers(len(act)))]
        return np.array([tb.col[x] for s in pl.arcs[g] for x in s[0]])
    v = tb.pr[srv] * np.exp(0.5 * rng.standard_normal(len(srv)))     # nút giá trị thấp
    return srv[np.argsort(v)[:m]]


def lns_chain(ctx, sol, lam, front, iters=30, frac=0.3, routes=None, arcs=None, temp=2e-3):
    """Một chuỗi LNS từ `sol` theo lambda (routes / arcs: điểm xuất phát khác, vd sau đột biến lộ trình).
    front: Front dùng chung, được cập nhật tại chỗ. Trả list Sol vào được archive."""
    inst, P, rng = ctx.inst, ctx.inst.P, ctx.rng
    tb = getattr(ctx, "_lns_tb", None)
    if tb is None:
        tb = ctx._lns_tb = Tables(inst)
    cur = Plan.of(tb, routes if routes is not None else sol.routes, arcs if arcs is not None else sol.arcs)
    if any(u > P.T + EPS for u in cur.used):
        return []
    w = (float(lam[0]), float(lam[1]))
    G = lambda p: w[0] * p.profit / P.f1_ref - w[1] * p.energy / P.f2_ref
    found = {}

    def visit(p):
        o1, o2 = 1.0 - p.profit / P.f1_ref, p.energy / P.f2_ref
        if front.enters(o1, o2):
            front.add(o1, o2)
            found[round(p.profit)] = (p.energy, p.to_arcs())       # giữ năng lượng thấp nhất mỗi mức giá trị

    gcur = G(cur)
    best, gbest = cur, gcur
    tp = P.theta / max(0.05, P.T)                                   # thang giá thời gian (Wh / giờ)
    for it in range(iters):
        q = cur.copy()
        ch = q.remove(_destroy_cols(q, rng, frac)) if (it or routes is None) else set()
        visit(q)
        mu = 0.0 if rng.random() < 0.3 else tp * 10.0 ** rng.uniform(-1.0, 1.5)
        ch |= q.fill(w, mu, rng, 0.0 if rng.random() < 0.2 else 0.3, rng.random() < 0.6, visit)
        q.reorder(ch)
        visit(q)
        g = G(q)
        t = temp * (1.0 - it / iters) + 1e-9
        if g >= gcur or rng.random() < np.exp((g - gcur) / t):
            cur, gcur = q, g
            if g > gbest + 1e-12:
                best, gbest = q, g
        elif it % 10 == 9:
            cur, gcur = best, gbest
    out = []
    for _, a in found.values():
        st = build_state(P, cur.routes, a)                          # simulator của moo là trọng tài
        if st is not None and st.feasible:
            out.append(Sol(P, cur.routes, a, st))
    return out
