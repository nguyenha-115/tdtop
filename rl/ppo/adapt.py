"""Thích nghi trực tuyến theo instance (self-imitation trên archive).

Trong lúc PPOPS chạy, cứ `every` thế hệ mạng được cập nhật để tăng log-likelihood của các lời giải
không bị trội trong archive (teacher forcing, mỗi lời giải với λ đã gán cho nó). Chỉ một phần nhỏ tham số
được học (adapter FiLM theo λ, con trỏ, tùy chọn cả glimpse/ngữ cảnh); encoder giữ nguyên nên H của
instance không phải tính lại. Ý tưởng: EAS (Hottung et al., ICLR 2022) và self-improvement / SIL
(Pirnay & Grimm 2024; Luo et al. 2024), cùng ý "học lệch về mẫu không bị trội" của PCD (ICLR 2026).
"""
import numpy as np
import torch

from .env import Env
from .model import collate
from .operators import all_arcs

PARAM_SETS = {
    "adapter": ("adapter.",),
    "head": ("adapter.", "wq.", "wk."),
    "dec": ("adapter.", "wq.", "wk.", "glimpse.", "ctx.", "glob.", "dyn.", "spec", "stage."),
}


class TFEnv(Env):
    """Áp dụng nguyên một lời giải (teacher forcing) và ghi lại (quan sát, hành động) ở mọi bước mà
    mạng thật sự phải chọn (> 1 hành động hợp lệ)."""

    def __init__(self, *a, **k):
        self.rec = []
        super().__init__(*a, **k)

    def _guide(self, mask):
        g = super()._guide(mask)
        if g is not None and not self.done and mask[g] and mask.sum() > 1:
            self.rec.append((self._observe(mask), int(g)))
        return g


def demo_steps(inst, sol, lam, aug):
    guide = {kk: [list(s) for s in v] for kk, v in sol.arcs.items()}
    for kk in all_arcs(sol.routes):
        guide.setdefault(kk, [])
    e = TFEnv(inst, lam, aug=aug, route_guide=sol.routes, arc_guide=guide, guide_free=False)
    return e.rec


class OnlineAdapter:

    def __init__(self, ctx, every=5, lr=1e-3, n_sols=48, steps=2, mb=1024, params="head", ent=0.0):
        self.ctx, self.every, self.n_sols, self.steps, self.mb, self.ent = ctx, every, n_sols, steps, mb, ent
        net = ctx.policy
        pref = PARAM_SETS[params]
        self.params = [p for n, p in net.named_parameters() if n.startswith(pref)]
        for p in net.parameters():
            p.requires_grad_(False)
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.n_upd, self.last_loss = 0, None

    def due(self, g):
        return self.every > 0 and g % self.every == 0

    def update(self, sols):
        ctx, rng = self.ctx, self.ctx.rng
        sols = [s for s in sols if s.feasible and s.lam is not None]
        if not sols:
            return None
        if len(sols) > self.n_sols:
            sols = [sols[i] for i in rng.choice(len(sols), self.n_sols, replace=False)]
        obs, act = [], []
        for s in sols:
            for o, a in demo_steps(ctx.inst, s, s.lam, int(rng.integers(ctx.n_aug))):
                obs.append(o)
                act.append(a)
        if not obs:
            return None
        net, H = ctx.policy, ctx.enc
        act_t = torch.as_tensor(act)
        tot, cnt = 0.0, 0
        with torch.enable_grad():
            for _ in range(self.steps):
                for idx in np.array_split(rng.permutation(len(obs)), max(1, int(np.ceil(len(obs) / self.mb)))):
                    bt = collate([obs[i] for i in idx])
                    logp, _ = net(H, bt)
                    a = act_t[idx].to(logp.device)
                    nll = -logp.gather(1, a[:, None]).squeeze(1).mean()
                    loss = nll
                    if self.ent > 0:
                        p = logp.exp()
                        loss = loss - self.ent * (-(p * logp.clamp_min(-1e4)).sum(1).mean())
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                    self.opt.step()
                    tot += float(nll.detach()) * len(idx)
                    cnt += len(idx)
        ctx.prior_cache.clear()
        self.n_upd += 1
        self.last_loss = tot / max(1, cnt)
        return self.last_loss
