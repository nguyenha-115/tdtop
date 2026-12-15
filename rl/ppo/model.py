"""Mạng actor-critic cho PPO và hàm chạy song song nhiều môi trường.

    Encoder : Linear(đặc trưng tĩnh) -> TransformerEncoder (pre-norm)          -> H [A, n, d]   (1 lần / instance)
    Ngữ cảnh: [mean H, H[cur], H[a], H[b], MLP(glob) + emb(giai đoạn)]           -> c [B, d]
    Khóa    : H[aug] + W_dyn * dyn (đặc trưng động theo từng nút) ; 2 khóa đặc biệt học được (+ emb giai đoạn)
    Actor   : glimpse MHA(c; khóa) -> con trỏ C*tanh(q.k/sqrt(d)) -> log-softmax có mask
    Critic  : MLP([c, glimpse]) -> V(s, lambda)   (dùng chung thân mạng với actor; với baseline nhóm, critic chỉ để
              theo dõi và học trên đặc trưng detach -> mất mát giá trị không kéo thân mạng)
    latent(): ngữ cảnh với lambda bị che -> biểu diễn không phụ thuộc mục tiêu cho mất mát OADM (COLA) khi huấn luyện
    Adapter : g <- g + W2 relu(FiLM_lambda(W1 g))   (lớp residual có điều kiện theo lambda, huấn luyện cùng toàn
              mạng; W2 khởi tạo 0 -> mạng nạp từ checkpoint cũ cho đầu ra y hệt)
"""

import math

import numpy as np
import torch
import torch.nn as nn

from .common import N_AUG, STATIC_DIM
from .env import DYN, GLOB

NEG = -1e9
DEVICE = torch.device("cpu")     # đặt bằng set_device() (ppo/train.py --device cuda); giải (solve / nsga2) luôn chạy CPU


def set_device(name="auto"):
    global DEVICE
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    DEVICE = torch.device(name)
    return DEVICE


class PPONet(nn.Module):
    def __init__(self, d=128, layers=3, heads=8, ffn=512, C=10.0):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, ffn=ffn, C=C)
        self.d, self.C = d, C
        self.inp = nn.Linear(STATIC_DIM, d)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        self.stage = nn.Embedding(2, d)
        self.dyn = nn.Linear(DYN, d)
        self.glob = nn.Sequential(nn.Linear(GLOB, d), nn.ReLU(), nn.Linear(d, d))
        self.ctx = nn.Sequential(nn.Linear(5 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.spec = nn.Parameter(torch.randn(2, d) * 0.1)
        self.glimpse = nn.MultiheadAttention(d, heads, batch_first=True)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.value = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.adapter = Adapter(d)

    def encode(self, static):
        """static: tensor [A, n, STATIC_DIM] -> H [A, n, d]."""
        return self.enc_norm(self.enc(self.inp(static)))

    def _context(self, H, bt, glob):
        """-> (keys [B, n+2, d], c [B, d])."""
        Ha = H[bt["aug"]]                                                   # [B, n, d]
        B = Ha.shape[0]
        ar = torch.arange(B, device=H.device)
        se = self.stage(bt["stage"])                                        # [B, d]
        keys = torch.cat([Ha + self.dyn(bt["dyn"]), self.spec[None] + se[:, None, :]], 1)   # [B, n+2, d]
        c = self.ctx(torch.cat([Ha.mean(1), Ha[ar, bt["cur"]], Ha[ar, bt["a"]], Ha[ar, bt["b"]],
                                self.glob(glob) + se], -1))
        return keys, c

    def latent(self, H, bt):
        """Biểu diễn trạng thái KHÔNG phụ thuộc mục tiêu (lambda bị che) cho OADM của COLA: cùng thân mạng với
        actor nên mất mát động học tiềm ẩn định hình biểu diễn dùng chung cho mọi sở thích.
        -> (z [B, d], khóa của các hành động keys [B, n+2, d])."""
        glob = bt["glob"].clone()
        glob[:, 10:12] = 0.0
        keys, z = self._context(H, bt, glob)
        return z, keys

    def forward(self, H, bt, detach_v=False):
        """detach_v=True: critic học trên đặc trưng đã cắt gradient -> mất mát giá trị không kéo thân mạng dùng chung
        (critic không tham gia tính lợi thế khi dùng baseline nhóm)."""
        keys, c = self._context(H, bt, bt["glob"])
        logp, cg = self.head(keys, c, bt)
        v = self.value(cg.detach() if detach_v else cg).squeeze(-1)       # critic không qua adapter
        return logp, v

    def head(self, keys, c, bt):
        """Đầu actor (glimpse - adapter - con trỏ) trên khóa / ngữ cảnh -> (log pi [B, n+2], [c, glimpse])."""
        g, _ = self.glimpse(c[:, None, :], keys, keys, key_padding_mask=~bt["mask"], need_weights=False)
        g = g.squeeze(1)
        cg = torch.cat([c, g], -1)
        g = self.adapter(g, bt["glob"][:, 10:12])
        u = self.C * torch.tanh((self.wq(g)[:, None, :] * self.wk(keys)).sum(-1) / math.sqrt(self.d))
        return torch.log_softmax(u.masked_fill(~bt["mask"], NEG), -1), cg

    def save(self, path, extra=None):
        from .env import Env
        torch.save({"cfg": self.cfg, "state": {k: v.detach().cpu() for k, v in self.state_dict().items()}, "algo": "ppo", "insert": Env.INSERT,
                    **(extra or {})}, path)

    @staticmethod
    def load(path):
        """Nạp mạng và đặt chế độ dựng sortie của Env theo checkpoint (checkpoint cũ không có khóa -> nối cuối)."""
        from .env import Env
        ck = torch.load(path, map_location="cpu", weights_only=False)
        Env.INSERT = bool(ck.get("insert", False))
        net = PPONet(**ck["cfg"])
        missing, unexpected = net.load_state_dict(ck["state"], strict=False)
        bad = [k for k in missing if not k.startswith("adapter.")] + list(unexpected)
        if bad:
            raise RuntimeError(f"checkpoint không khớp mạng PPO: {bad}")
        return net, ck


class Adapter(nn.Module):
    """Lớp thích nghi residual có điều kiện lambda (FiLM + MLP), đầu ra = 0 lúc khởi tạo."""

    def __init__(self, d, hidden=None):
        super().__init__()
        h = hidden or d
        self.lam = nn.Sequential(nn.Linear(2, h), nn.ReLU())
        self.fc1 = nn.Linear(d, h)
        self.film = nn.Linear(h, 2 * h)
        self.fc2 = nn.Linear(h, d)
        self.reset()

    def reset(self):
        with torch.random.fork_rng(devices=[]):   # không làm lệch chuỗi ngẫu nhiên của lần lấy mẫu sau
            torch.manual_seed(12345)
            for m in (self.lam[0], self.fc1, self.film):
                m.reset_parameters()
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, g, lam):
        z = self.lam(lam)
        gamma, beta = self.film(z).chunk(2, -1)
        h = torch.relu(self.fc1(g) * (1.0 + gamma) + beta)
        return g + self.fc2(h)


# ====================================================================
# Gom quan sát thành tensor
# ====================================================================
def collate(obs):
    t = lambda key, dt: torch.as_tensor(np.stack([o[key] for o in obs]) if isinstance(obs[0][key], np.ndarray)
                                        else np.array([o[key] for o in obs]), dtype=dt)
    out = {"stage": t("stage", torch.long), "cur": t("cur", torch.long), "a": t("a", torch.long),
           "b": t("b", torch.long), "aug": t("aug", torch.long), "dyn": t("dyn", torch.float32),
           "glob": t("glob", torch.float32), "mask": t("mask", torch.bool)}
    return {k: v.to(DEVICE) for k, v in out.items()} if DEVICE.type != "cpu" else out


def encode_instance(net, inst, n_aug=N_AUG, grad=False):
    with torch.set_grad_enabled(grad):
        return net.encode(torch.from_numpy(inst.static_aug(n_aug)).to(DEVICE))


@torch.no_grad()
def rollout(net, inst, envs, H=None, greedy=False, record=True, chunk=512):
    """Chạy đồng thời các env (cùng một instance) tới khi xong."""
    H = encode_instance(net, inst) if H is None else H
    while True:
        live = [e for e in envs if not e.done]
        if not live:
            break
        for s in range(0, len(live), chunk):
            part = live[s:s + chunk]
            logp, v = net(H, collate([e.obs for e in part]))
            act = logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1).squeeze(-1)
            lpa = logp.gather(1, act[:, None]).squeeze(1)
            for e, a, lp, vv in zip(part, act.tolist(), lpa.tolist(), v.tolist()):
                e.step(a, lp, vv, record)
    return envs
