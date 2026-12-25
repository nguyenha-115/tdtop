import numpy as np

from .common import EPS, State, sortie_metrics

DYN, GLOB = 6, 12
# v2 (đặc trưng thang phần thưởng): env luôn tính đủ, mạng v1 chỉ đọc dyn_dim / glob_dim cột đầu
DYN_FULL, GLOB_FULL = 9, 13
FEAT_DIMS = {"v1": (DYN, GLOB), "v2": (DYN_FULL, GLOB_FULL)}
INFEASIBLE_PENALTY = 1.0


class Env:

    INSERT = False

    def __init__(self, inst, lam, aug=0, route_guide=None, arc_guide=None, guide_free=True, blocked=None):
        self.I, self.P = inst, inst.P
        P = self.P
        self.n = inst.n
        self.lam = np.asarray(lam, dtype=float)
        self.aug = int(aug)
        self.route_guide = route_guide
        self.arc_guide = arc_guide
        self.guide_free = guide_free
        self.blocked = np.zeros(self.n, bool)
        for v in (blocked or ()):
            self.blocked[int(v)] = True
        self.traj = []
        self.obs = None
        self.done = False
        self._acc = 0.0
        self.stage = 1
        self.k, self.cur, self.t = 0, 0, 0.0
        self.routes = [[] for _ in range(P.num_trucks)]
        self.unvisited = np.zeros(self.n, bool)
        self.unvisited[inst.road] = True
        self.st = None
        self._advance()

    def step(self, action, logp=0.0, value=0.0, record=True):
        if record:
            self.traj.append({**self.obs, "act": int(action), "logp": float(logp), "value": float(value), "r": 0.0})
        self._acc = 0.0
        self._apply(int(action))
        self._advance()
        if record:
            self.traj[-1]["r"] += self._acc

    def _advance(self):
        self.obs = None
        while not self.done:
            mask = self._mask()
            g = self._guide(mask)
            if g is not None:
                self._apply(g, append=True)
                continue
            if self.stage == 2 and self.blocked.any():
                mask[:self.n] &= ~self.blocked
            n_legal = int(mask.sum())
            if n_legal == 0:
                self._repair()
                continue
            if n_legal == 1:
                self._apply(int(np.flatnonzero(mask)[0]))
                continue
            self.obs = self._observe(mask)
            return

    def _guide(self, mask):
        n = self.n
        if self.stage == 1:
            if self.route_guide is None:
                return None
            for j in self.route_guide[self.k]:
                if self.unvisited[j]:
                    return int(j) if mask[j] else None
            return n if mask[n] else None
        if self.arc_guide is None:
            return None
        k, idx = self.arcs[self.ai]
        if (k, idx) not in self.arc_guide:
            if self.guide_free:
                return None
            seq = []
        else:
            lst = sorted(self.arc_guide[(k, idx)], key=lambda s: s[0])
            seq = lst[self.m] if self.m < len(lst) else []
        pos = len(self.seq)
        if pos < len(seq):
            if not self.INSERT:
                if mask[seq[pos]]:
                    return int(seq[pos])
            else:
                if pos == 0:
                    self._gok = self._seq_ok(seq)
                if (self._gok and self.avail[seq[pos]]) or self._mask2(append=True)[seq[pos]]:
                    return int(seq[pos])
        return n if self.seq else n + 1

    def _seq_ok(self, seq):
        if not all(self.avail[x] for x in seq):
            return False
        k, idx, a, b, tg = self._arc()
        F, E, _, _ = sortie_metrics(self.P, list(seq), a, b, tg)
        dur = self.st.dur[k][idx]
        return E <= self.P.theta + 1e-6 and self.st.used[k] - dur + max(dur, F) <= self.P.T + EPS

    def _mask(self):
        return self._mask1() if self.stage == 1 else self._mask2()

    def _mask1(self):
        I, P, n = self.I, self.P, self.n
        m = np.zeros(n + 2, bool)
        m[:n] = self.unvisited & (self.t + I.tt[self.cur] + I.tt[:, P.end] <= P.T + EPS)
        last = self.k == P.num_trucks - 1
        m[n] = (not self.unvisited.any()) or not last
        return m

    def _arc(self):
        k, idx = self.arcs[self.ai]
        nl = self.st.nl[k]
        return k, idx, nl[idx], nl[idx + 1], self.st.tG[k][idx]

    def _cand2(self, append=None):
        I, P = self.I, self.P
        k, idx, a, b, tg = self._arc()
        dur = self.st.dur[k][idx]
        if append is None:
            append = not self.INSERT
        if append:
            l = self.seq[-1] if self.seq else a
            F = self.Fp + I.ut[l] + I.sv + I.ut[:, b]
            E = (self.Efp + I.ee[l] + I.ee[:, b] + P.p_srv * (self.ssum + I.sv)
                 + P.p_hover * np.maximum(0.0, tg - F))
        else:
            prev = np.array([a] + self.seq)
            nxt = np.array(self.seq + [b])
            Fc, Efc = (self.Fc, self.Efc) if self.seq else (I.ut[a, b], I.ee[a, b])
            dF = I.ut[prev] + I.ut[:, nxt].T - I.ut[prev, nxt][:, None]
            dE = I.ee[prev] + I.ee[:, nxt].T - I.ee[prev, nxt][:, None]
            Fp = Fc + dF + I.sv[None, :]
            Ep = (Efc + dE + P.p_srv * (self.ssum + I.sv)[None, :]
                  + P.p_hover * np.maximum(0.0, tg - Fp))
            self._pos = Ep.argmin(0)
            col = np.arange(self.n)
            F, E = Fp[self._pos, col], Ep[self._pos, col]
        used = self.st.used[k] - dur + np.maximum(dur, F)
        return F, E, used

    def _mask2(self, append=None):
        P, n = self.P, self.n
        m = np.zeros(n + 2, bool)
        _, E, used = self._cand2(append)
        m[:n] = self.avail & (E <= P.theta + 1e-6) & (used <= P.T + EPS)
        m[n] = len(self.seq) > 0
        m[n + 1] = len(self.seq) == 0
        return m

    def _apply(self, a, append=False):
        if self.stage == 1:
            self._apply1(a)
        else:
            self._apply2(a, append)

    def _apply1(self, a):
        I, P, n = self.I, self.P, self.n
        if a < n:
            self.routes[self.k].append(a)
            self.t += I.tt[self.cur, a]
            self.cur = a
            self.unvisited[a] = False
        elif self.unvisited.any() and self.k < P.num_trucks - 1:
            self.k, self.cur, self.t = self.k + 1, 0, 0.0
        else:
            self._start_stage2()

    def _repair(self):
        I, P = self.I, self.P
        r = self.routes[self.k]
        for v in np.flatnonzero(self.unvisited):
            nl = [0] + r + [P.end]
            cost = [I.tt[nl[i], v] + I.tt[v, nl[i + 1]] - I.tt[nl[i], nl[i + 1]] for i in range(len(nl) - 1)]
            r.insert(int(np.argmin(cost)), int(v))
        self.unvisited[:] = False
        self._start_stage2()

    def _start_stage2(self):
        P = self.P
        self.st = State(P, self.routes)
        self.stage = 2
        if not self.st.feasible:
            self._acc -= INFEASIBLE_PENALTY
            self.done = True
            return
        self.arcs = [(k, idx) for k in range(P.num_trucks) if P.R[k] > 0 and P.cap[k] > 0
                     for idx in range(len(self.st.tG[k]))]
        self.avail = self.I.reach.copy()
        self.ai, self.m = 0, 0
        self._reset_seq()
        if not self.arcs or not self.avail.any():
            self.done = True

    def _reset_seq(self):
        self.seq, self.Fp, self.Efp, self.ssum = [], 0.0, 0.0, 0.0
        self.Fc, self.Efc, self.last = 0.0, 0.0, None

    def _apply2(self, a, append=False):
        I, P, n = self.I, self.P, self.n
        k, idx, la, lb, tg = self._arc()
        w1, w2 = self.lam
        if a < n:
            if self.INSERT:
                if append or not self.seq:
                    pos = len(self.seq)
                else:
                    self._cand2(append=False)
                    pos = int(self._pos[a])
                nl = [la] + self.seq + [lb]
                p, q = nl[pos], nl[pos + 1]
                self.Fc = ((self.Fc if self.seq else I.ut[la, lb]) + I.ut[p, a] + I.ut[a, q] - I.ut[p, q] + I.sv[a])
                self.Efc = ((self.Efc if self.seq else I.ee[la, lb]) + I.ee[p, a] + I.ee[a, q] - I.ee[p, q])
                self.ssum += I.sv[a]
                self.seq.insert(pos, a)
                self.last = a
            else:
                l = self.seq[-1] if self.seq else la
                self.Fp += I.ut[l, a] + I.sv[a]
                self.Efp += I.ee[l, a]
                self.ssum += I.sv[a]
                self.seq.append(a)
            self.avail[a] = False
            self.blocked[a] = False
            self._acc += w1 * I.profit[a] / P.f1_ref
        elif a == n:
            F, E, Ef, Es = sortie_metrics(P, self.seq, la, lb, tg)
            self.st.attach(k, idx, self.seq, F, E, Ef, Es)
            self._acc -= w2 * E / P.f2_ref
            self._reset_seq()
            self.m += 1
            if self.m >= P.R[k] or self.st.cnt[k] >= P.cap[k]:
                self._next_arc()
        else:
            self._next_arc()

    def _next_arc(self):
        P = self.P
        self.ai += 1
        self.m = 0
        while self.ai < len(self.arcs) and self.st.cnt[self.arcs[self.ai][0]] >= P.cap[self.arcs[self.ai][0]]:
            self.ai += 1
        if self.ai >= len(self.arcs) or not self.avail.any():
            self.done = True

    def _observe(self, mask):
        I, P, n = self.I, self.P, self.n
        T = max(P.T, 1e-9)
        dyn = np.zeros((n, DYN_FULL), np.float32)
        glob = np.zeros(GLOB_FULL, np.float32)
        glob[10:12] = self.lam
        if self.stage == 1:
            cur, a, b = self.cur, self.cur, P.end
            dyn[:, 0] = self.unvisited
            dyn[:, 1] = I.tt[self.cur] / T
            dyn[:, 2] = (self.t + I.tt[self.cur] + I.tt[:, P.end]) / T
            dyn[:, 5] = ~self.unvisited
            glob[1] = self.k / max(1, P.num_trucks)
            glob[2] = self.t / T
            glob[9] = self.unvisited.sum() / max(1, P.num_road)
        else:
            k, idx, a, b, tg = self._arc()
            cur = (self.last if self.INSERT else self.seq[-1]) if self.seq else a
            _, E, used = self._cand2()
            slack = max(T - self.st.used[k], 1e-9)
            dyn[:, 0] = self.avail
            dyn[:, 1] = I.ut[cur] / T * 10.0
            dyn[:, 2] = np.clip(E / P.theta, 0.0, 2.0)
            dyn[:, 3] = np.clip((used - self.st.used[k]) / slack, 0.0, 2.0)
            dyn[:, 5] = ~self.avail & I.is_info
            glob[0] = 1.0
            glob[1] = k / max(1, P.num_trucks)
            glob[2] = self.st.used[k] / T
            glob[3] = self.ai / max(1, len(self.arcs))
            glob[4] = self.m / max(1, P.R[k])
            glob[5] = min(1.0, self.st.cnt[k] / max(1, P.cap[k]))
            glob[6] = len(self.seq) / 5.0
            e_cur = sortie_metrics(P, self.seq, a, b, tg)[1] if self.seq else 0.0
            glob[7] = e_cur / P.theta
            glob[8] = float((I.profit * self.avail).sum() / P.f1_ref)
            # v2: lợi ích / chi phí biên theo đúng thang của phần thưởng (nhân c = số nút với tới được để ~O(1))
            c = float(max(1, I.reach.sum()))
            w1, w2 = self.lam
            va = mask[:n]
            gain = I.profit / P.f1_ref * c
            cost = np.clip((E - e_cur) / P.f2_ref * c, 0.0, 10.0)
            dyn[:, 6] = np.where(va, gain, 0.0)
            dyn[:, 7] = np.where(va, cost, 0.0)
            dyn[:, 8] = np.where(va, np.clip(w1 * gain - w2 * cost, -10.0, 10.0), 0.0)
            glob[12] = min(10.0, e_cur / P.f2_ref * c)
        dyn[:, 4] = mask[:n]
        return {"stage": self.stage - 1, "cur": int(cur), "a": int(a), "b": int(b), "aug": self.aug,
                "dyn": dyn, "glob": glob, "mask": mask}

    @property
    def feasible(self):
        return self.st is not None and self.st.feasible

    def objectives(self):
        return (self.st.profit, self.st.energy) if self.feasible else None
