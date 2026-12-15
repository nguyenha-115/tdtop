"""Lời giải, Pareto và vô hướng hóa cho NSGA-II + PPO.

Lời giải = (routes, arcs); arcs: {(k, idx): [seq, ...]} chỉ gồm cung có sortie. Simulator của moo (State) là trọng tài
về khả thi và mục tiêu.
"""

import numpy as np

from .common import State, sortie_metrics


# ====================================================================
# Vô hướng hóa  -  G càng lớn càng tốt
# ====================================================================
def normalize(P, f1, f2):
    return 1.0 - np.asarray(f1) / P.f1_ref, np.asarray(f2) / P.f2_ref


def scalarize(P, f1, f2, lam, kind="tcheby", eps=1e-3):
    """Tchebycheff (mặc định, z* = (-eps,-eps)) hoặc tổng có trọng số. f1,f2 có thể là mảng; lam: (2,) hoặc (...,2)."""
    o1, o2 = normalize(P, f1, f2)
    lam = np.asarray(lam, dtype=float)
    l1, l2 = lam[..., 0], lam[..., 1]
    if kind == "tcheby":
        return -np.maximum(l1 * (o1 + eps), l2 * (o2 + eps))
    return l1 * (1.0 - o1) - l2 * o2


# ====================================================================
# Pareto (cực tiểu hóa)
# ====================================================================
def dominates_matrix(F):
    A, B = F[:, None, :], F[None, :, :]
    return (A <= B).all(2) & (A < B).any(2)       # D[i,j]: i trội j


def nd_mask(F):
    F = np.asarray(F, dtype=float)
    if len(F) == 0:
        return np.zeros(0, dtype=bool)
    return ~dominates_matrix(F).any(0)


def nd_sort(F):
    """Trả về list các front (mảng chỉ số)."""
    F = np.asarray(F, dtype=float)
    if len(F) == 0:
        return []
    D = dominates_matrix(F)
    cnt = D.sum(0)
    cur = np.flatnonzero(cnt == 0)
    fronts = []
    while len(cur):
        fronts.append(cur)
        nxt = []
        for p in cur:
            qs = np.flatnonzero(D[p])
            cnt[qs] -= 1
            nxt.extend(qs[cnt[qs] == 0].tolist())
        cur = np.array(nxt, dtype=int)
    return fronts


def crowding(F):
    F = np.asarray(F, dtype=float)
    n = len(F)
    cd = np.zeros(n)
    if n <= 2:
        return np.full(n, 1e9)
    for m in range(F.shape[1]):
        o = np.argsort(F[:, m], kind="stable")
        v = F[o, m]
        cd[o[0]] = cd[o[-1]] = 1e9
        sc = (v[-1] - v[0]) or 1.0
        cd[o[1:-1]] += (v[2:] - v[:-2]) / sc
    return cd


def hv2d(F, ref=(1.0, 1.0)):
    """HV 2D cực tiểu trên (o1 = 1 - f1/F1_REF, o2 = f2/F2_REF), ref (1, 1) - cùng thang với moo."""
    F = np.asarray(F, dtype=float)
    if len(F) == 0:
        return 0.0
    F = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    F = F[np.argsort(F[:, 0], kind="stable")]
    hv, prev = 0.0, ref[1]
    for x, y in F:
        if y < prev:
            hv += (ref[0] - x) * (prev - y)
            prev = y
    return float(hv)


# ====================================================================
# Lời giải = (routes, arcs); arcs: {(k, idx): [seq, ...]} chỉ gồm cung có sortie
# ====================================================================
def build_state(P, routes, arcs):
    """Dựng State (simulator moo). Trả None nếu vi phạm (42),(44),(50),|Q_k|, pin (60)."""
    st = State(P, routes)
    seen = set()
    for (k, idx), seqs in arcs.items():
        if idx >= len(st.tG[k]) or len(seqs) > P.R[k]:
            return None
        tg = st.tG[k][idx]
        a, b = st.nl[k][idx], st.nl[k][idx + 1]
        for seq in seqs:
            if not seq:
                return None
            for x in seq:
                if x in seen or P.nodes[x].kind != "info":
                    return None
                seen.add(x)
            F, E, Ef, Es = sortie_metrics(P, seq, a, b, tg)
            if E > P.theta + 1e-9:
                return None
            st.attach(k, idx, seq, F, E, Ef, Es)
    if any(st.cnt[k] > P.cap[k] for k in range(P.num_trucks)):
        return None
    return st


def signature(routes, arcs):
    return hash((tuple(tuple(r) for r in routes),
                 tuple(sorted((key, tuple(sorted(tuple(s) for s in v))) for key, v in arcs.items() if v))))


class Sol:
    """Một lời giải: routes, arcs, f1, f2, feasible."""
    __slots__ = ("routes", "arcs", "f1", "f2", "feasible", "sig", "obj", "rank", "crowd", "lam", "op")

    def __init__(self, P, routes, arcs, st=None):
        self.routes = [list(r) for r in routes]
        self.arcs = {k: [list(s) for s in v] for k, v in arcs.items() if v}
        st = st or build_state(P, self.routes, self.arcs)
        if st is None:
            self.f1, self.f2, self.feasible = 0, 0.0, False
        else:
            self.f1, self.f2, self.feasible = st.profit, st.energy, st.feasible
        self.sig = signature(self.routes, self.arcs)
        o1, o2 = P.normalize(self.f1, self.f2)
        self.obj = np.array([o1, o2])
        self.rank, self.crowd, self.lam, self.op = 0, 0.0, None, ""

    def copy_plan(self):
        return [list(r) for r in self.routes], {k: [list(s) for s in v] for k, v in self.arcs.items()}


def route_time(inst, r):
    tG = inst.tG
    t, cur = 0.0, 0
    for j in r:
        t += tG[cur, j]
        cur = j
    return t + tG[cur, inst.end]


def assign_lambda(P, objs_f, ref_f, Lam, kind="tcheby"):
    """Mục 6.2: lambda(s) = argmax_lam [G_lam(s) - max_{s' in A} G_lam(s')]. objs_f, ref_f: mảng (m,2) của (f1,f2).
    kind: cách vô hướng hóa mà policy được huấn luyện ("tcheby" | "weighted") để lambda gán khớp nghĩa với policy."""
    Gs = scalarize(P, objs_f[:, 0][:, None], objs_f[:, 1][:, None], Lam[None, :, :], kind)
    Gr = scalarize(P, ref_f[:, 0][:, None], ref_f[:, 1][:, None], Lam[None, :, :], kind).max(0)
    return Lam[np.argmax(Gs - Gr[None, :], axis=1)]
