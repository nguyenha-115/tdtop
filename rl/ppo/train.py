import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "rl.ppo"

import argparse
import csv
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import N_AUG, Instance, das_dennis, gen_train_data, hv_norm, load_config, nondominated, rl_path, set_seed
from .env import Env, FEAT_DIMS
from . import model as _m
from . import operators as _ops
from . import repair as _rep
from .sol import Sol
from .model import PPONet, collate, encode_instance, rollout


def collect(net, inst, n_traj, rng, group=1):
    if group <= 1:
        w = rng.uniform(0.0, 1.0, size=n_traj)
        envs = [Env(inst, (wi, 1.0 - wi), aug=int(rng.integers(N_AUG))) for wi in w]
        for i, e in enumerate(envs):
            e.gid = i
    else:
        envs = []
        for gi, wi in enumerate(rng.uniform(0.0, 1.0, size=max(1, n_traj // group))):
            augs = rng.permutation(N_AUG)[:group] if group <= N_AUG else rng.integers(N_AUG, size=group)
            for a in augs:
                e = Env(inst, (wi, 1.0 - wi), aug=int(a))
                e.gid = gi
                envs.append(e)
    rollout(net, inst, envs)
    return envs


class _LiteCtx:
    """ctx tối thiểu cho các hàm toán tử (O2/O3 spec, O4, đánh bóng) khi huấn luyện; không cần mạng."""

    def __init__(self, inst, rng):
        self.inst, self.rng = inst, rng
        self.scalar, self.guide_p, self.prior_cache, self.n_aug = "weighted", 0.0, {}, N_AUG


def env_sol(inst, e):
    P = inst.P
    if e.st is None:
        return None
    arcs = {(k, idx): [list(s["seq"]) for s in e.st.sorties[k][idx]]
            for k in range(P.num_trucks) for idx in range(len(e.st.tG[k])) if e.st.sorties[k][idx]}
    return Sol(P, e.routes, arcs)


def make_parents(net, inst, lams, rng, H, ls_steps):
    """Cha giống phân phối cha trong PPOPS: mạng lấy mẫu, rồi O4 (leo đồi theo λ) + đánh bóng."""
    ctx = _LiteCtx(inst, rng)
    envs = [Env(inst, lam, aug=int(rng.integers(N_AUG))) for lam in lams]
    rollout(net, inst, envs, H=H, record=False)
    out = []
    for e, lam in zip(envs, lams):
        s = env_sol(inst, e) if e.feasible else None
        if s is not None and s.feasible:
            if ls_steps > 0:
                s = _ops.o4_local_search(ctx, s, lam, ls_steps, None, 0.3)[0]
            s = _ops.polish_sols(ctx, [s])[0]
            s.lam = lam
        out.append(s if s is not None and s.feasible else None)
    return out


def collect_repair(net, inst, n_traj, rng, group, args):
    """Episode phá-xây đúng như O2 / O3 trong PPOPS: phần giữ lại của cha được áp dụng bằng teacher forcing,
    mạng chỉ dựng phần bị phá. Các quỹ đạo của một nhóm dùng chung cha, phần phá và λ (khác phép D4), nên
    lợi thế nhóm chỉ đo chất lượng phần mạng dựng."""
    ctx = _LiteCtx(inst, rng)
    n_g = max(1, n_traj // group)
    w = rng.uniform(0.0, 1.0, size=n_g)
    lams = [(wi, 1.0 - wi) for wi in w]
    w2 = np.clip(w + rng.normal(0.0, 0.1, size=n_g), 0.0, 1.0)
    H = encode_instance(net, inst)
    pars = make_parents(net, inst, lams + [(x, 1.0 - x) for x in w2], rng, H, args.repair_ls)
    envs = []
    for gi, lam in enumerate(lams):
        p1, p2 = pars[gi], pars[n_g + gi]
        spec = None
        if p1 is not None:
            if p2 is not None and rng.random() < args.repair_o3:
                spec = _ops.o3_specs(ctx, [(p1, p2)], [lam])[0]
            else:
                spec = _ops.o2_specs(ctx, [p1], [lam], rng.uniform(*args.repair_rho), 0.3)[0]
        augs = rng.permutation(N_AUG)[:group] if group <= N_AUG else rng.integers(N_AUG, size=group)
        for a in augs:
            if spec is None:
                e = Env(inst, lam, aug=int(a))
            else:
                e = Env(inst, lam, aug=int(a), route_guide=spec["route_guide"], arc_guide=spec["arc_guide"],
                        guide_free=True, blocked=spec["blocked"])
            e.gid = gi
            envs.append(e)
    rollout(net, inst, envs, H=H)
    return envs


@torch.no_grad()
def evaluate_repair(net, val, rng_seed=7, n_lam=6, ls_steps=20):
    """Validation cho vai trò sửa chữa. Cha độc lập với mạng (heuristic + O4 theo λ + đánh bóng, seed cố định,
    giống nhau với mọi checkpoint); phá như O2 (seed cố định); mạng dựng lại tham lam với 8 phép D4.
    Báo cáo HV(cha ∪ con) − HV(cha), trung bình qua instance."""
    from .sol import hv2d
    out = []
    for vi, inst in enumerate(val):
        rng = np.random.default_rng(rng_seed + vi)
        ctx = _LiteCtx(inst, rng)
        lams = [(w, 1.0 - w) for w in np.linspace(0.3, 1.0, n_lam)]
        heur = [s for s in _ops.heuristic_init(ctx, 4 * n_lam) if s.feasible]
        pars = []
        for i, lam in enumerate(lams):
            if not heur:
                break
            s = heur[min(len(heur) - 1, int((i + 0.5) / n_lam * len(heur)) + len(heur) // (2 * n_lam))]
            s = _ops.o4_local_search(ctx, s, lam, ls_steps, None, 0.3)[0]
            s = _ops.polish_sols(ctx, [s])[0]
            s.lam = lam
            pars.append(s)
        if not pars:
            continue
        specs = _ops.o2_specs(ctx, pars, [p.lam for p in pars], 0.3, 0.0)
        H = encode_instance(net, inst)
        envs = [Env(inst, sp["lam"], aug=a, route_guide=sp["route_guide"], arc_guide=sp["arc_guide"],
                    guide_free=True, blocked=sp["blocked"]) for sp in specs for a in range(N_AUG)]
        rollout(net, inst, envs, H=H, greedy=True, record=False)
        kids = [k for k in (env_sol(inst, e) for e in envs if e.feasible) if k is not None and k.feasible]
        F0 = np.array([p.obj for p in pars])
        F1 = np.array([p.obj for p in pars] + [k.obj for k in kids])
        out.append(hv2d(F1) - hv2d(F0))
    return float(np.mean(out)) if out else 0.0


def group_adv(envs):
    tot = {}
    for e in envs:
        tot.setdefault(e.gid, []).append(sum(s["r"] for s in e.traj))
    for e in envs:
        b = float(np.mean(tot[e.gid]))
        R = sum(s["r"] for s in e.traj)
        for s in e.traj:
            s["adv"] = R - b


def gae(envs, gamma, lam):
    for e in envs:
        nxt_v, last = 0.0, 0.0
        for s in reversed(e.traj):
            delta = s["r"] + gamma * nxt_v - s["value"]
            last = delta + gamma * lam * last
            s["adv"], s["ret"] = last, last + s["value"]
            nxt_v = s["value"]


def pack(inst, envs):
    steps = [s for e in envs for s in e.traj]
    if not steps:
        return None
    bt = collate(steps)
    dev = _m.DEVICE
    f = lambda k: torch.tensor([s[k] for s in steps], dtype=torch.float32, device=dev)
    gid, nxt, i0 = [], [], 0
    for e in envs:
        L = len(e.traj)
        gid += [getattr(e, "gid", 0)] * L
        nxt += list(range(i0 + 1, i0 + L)) + ([-1] if L else [])
        i0 += L
    return {"inst": inst, "bt": bt, "act": torch.tensor([s["act"] for s in steps], device=dev), "old_lp": f("logp"),
            "old_v": f("value"), "adv": f("adv"), "ret": f("ret"), "n": len(steps),
            "gid": np.asarray(gid), "nxt": torch.tensor(nxt, device=dev)}


def sub(bt, idx):
    return {k: v[idx] for k, v in bt.items()}


class Transition(nn.Module):

    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, z, ka):
        return self.net(torch.cat([z, ka], -1))


def head_params(net):
    skip = ("inp.", "enc.", "enc_norm.", "value.")
    return [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith(skip)]


def minibatches(d, args, rng):
    dev = _m.DEVICE
    if args.mb_mode == "lambda":
        out = []
        for g in rng.permutation(np.unique(d["gid"])):
            p = rng.permutation(np.flatnonzero(d["gid"] == g))
            out += [(int(g), torch.from_numpy(p[s:s + args.mb]).to(dev)) for s in range(0, len(p), args.mb)]
        return out
    perm = torch.from_numpy(rng.permutation(d["n"])).to(dev)
    return [(None, perm[s:s + args.mb]) for s in range(0, d["n"], args.mb)]


def surrogate(net, H, d, idx, args, detach_v=True):
    logp, v = net(H, sub(d["bt"], idx), detach_v=detach_v)
    lpa = logp.gather(1, d["act"][idx, None]).squeeze(1)
    ratio = torch.exp(lpa - d["old_lp"][idx])
    adv = d["adv"][idx]
    pol = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
    return pol, logp, v, lpa, ratio


def cor_term(net, H, d, g, pol, args, rng, st):
    groups = np.unique(d["gid"])
    if g is None:
        return None
    others = groups[groups != g]
    if not len(others):
        return None
    j = np.flatnonzero(d["gid"] == rng.choice(others))
    if len(j) > args.cor_mb:
        j = rng.choice(j, args.cor_mb, replace=False)
    jdx = torch.from_numpy(j).to(_m.DEVICE)
    pol_j, _, _, lpa_j, ratio_j = surrogate(net, H, d, jdx, args)
    ps = head_params(net)
    gi = torch.autograd.grad(pol, ps, retain_graph=True, allow_unused=True)
    gj = torch.autograd.grad(pol_j, ps, retain_graph=True, allow_unused=True)
    vi = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(gi, ps)])
    vj = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(gj, ps)])
    rho = float(torch.dot(vi, vj) / (vi.norm() * vj.norm() + 1e-12))
    st["rho"] += rho
    st["n_rho"] += 1
    w = max(args.cor_c - rho, 0.0)
    if w <= 0:
        return None
    kl = ((ratio_j - 1.0) - (lpa_j - d["old_lp"][jdx])).mean()
    st["n_cor"] += 1
    st["cor_kl"] += float(kl.detach())
    return args.cor_beta * w * kl


def oadm_term(net, trans, H, d, idx):
    nx = d["nxt"][idx]
    ok = nx >= 0
    if not bool(ok.any()):
        return None
    cur, nxt = idx[ok], nx[ok]
    z, keys = net.latent(H, sub(d["bt"], cur))
    ka = keys[torch.arange(len(cur), device=keys.device), d["act"][cur]]
    pred = trans(z, ka)
    with torch.no_grad():
        zt, _ = net.latent(H, sub(d["bt"], nxt))
    return (F.normalize(pred, dim=-1) - F.normalize(zt, dim=-1)).pow(2).sum(-1).mean()


def ppo_update(net, opt, data, args, c_h, rng, trans=None):
    st = {"pol": 0.0, "vloss": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0, "gnorm": 0.0, "ep": 0,
          "rho": 0.0, "n_rho": 0, "n_cor": 0, "cor_kl": 0.0, "oadm": 0.0, "n_oadm": 0}
    n_mb = 0
    params = list(net.parameters()) + (list(trans.parameters()) if trans is not None else [])
    for _ in range(args.epochs):
        kl_sum, cnt = 0.0, 0
        for di in rng.permutation(len(data)):
            d = data[di]
            for g, idx in minibatches(d, args, rng):
                H = encode_instance(net, d["inst"], grad=True)
                pol, logp, v, lpa, ratio = surrogate(net, H, d, idx, args, detach_v=args.vf_detach)
                if args.vclip:
                    v_c = d["old_v"][idx] + (v - d["old_v"][idx]).clamp(-args.vclip, args.vclip)
                    vl = torch.max((v - d["ret"][idx]) ** 2, (v_c - d["ret"][idx]) ** 2).mean()
                else:
                    vl = ((v - d["ret"][idx]) ** 2).mean()
                ent = -(logp.exp() * logp).sum(1).mean()
                loss = pol + args.vf_coef * vl - c_h * ent
                if args.cor_beta > 0:
                    cor = cor_term(net, H, d, g, pol, args, rng, st)
                    if cor is not None:
                        loss = loss + cor
                if trans is not None and args.oadm_coef > 0:
                    oa = oadm_term(net, trans, H, d, idx)
                    if oa is not None:
                        loss = loss + args.oadm_coef * oa
                        st["oadm"] += float(oa.detach())
                        st["n_oadm"] += 1
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
                opt.step()
                with torch.no_grad():
                    kl_sum += float((d["old_lp"][idx] - lpa).sum())
                    cnt += len(idx)
                    st["clip"] += float(((ratio - 1).abs() > args.clip).float().mean())
                st["pol"] += float(pol.detach())
                st["vloss"] += float(vl.detach())
                st["ent"] += float(ent.detach())
                st["gnorm"] += gn
                n_mb += 1
        st["ep"] += 1
        st["kl"] = kl_sum / max(1, cnt)
        if args.target_kl and st["kl"] > args.target_kl:
            break
    for k in ("pol", "vloss", "ent", "clip", "gnorm"):
        st[k] /= max(1, n_mb)
    st["cor_frac"] = st["n_cor"] / max(1, st["n_rho"])
    st["rho"] /= max(1, st["n_rho"])
    st["cor_kl"] /= max(1, st["n_cor"])
    st["oadm"] /= max(1, st["n_oadm"])
    return st


@torch.no_grad()
def evaluate(net, val, M=10):
    Lam = das_dennis(M)
    hvs, uts = [], []
    for inst in val:
        H = encode_instance(net, inst)
        envs = [Env(inst, lam, aug=a) for lam in Lam for a in range(N_AUG)]
        rollout(net, inst, envs, H=H, greedy=True, record=False)
        P = inst.P
        pts = [P.normalize(*e.objectives()) for e in envs if e.feasible]
        hvs.append(hv_norm(nondominated(pts, key=lambda p: p)))
        if pts:
            R = np.array([(1.0 - o1, -o2) for o1, o2 in pts])
            uts.append(float((Lam @ R.T).max(1).mean()))
    return float(np.mean(hvs)), float(np.mean(uts)) if uts else 0.0


def build_parser():
    p = argparse.ArgumentParser(description="PPO độc lập cho TD-TOP (mục ppo.train trong rl/config.yaml)")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--data-dir", type=str, help="thư mục dữ liệu train/val sinh tự động")
    p.add_argument("--sizes", nargs="+", help="kích thước train, vd: S10 S20 S30 L100")
    p.add_argument("--count", type=int, help="số instance mỗi (kích thước, phân bố)")
    p.add_argument("--data-seed", type=int)
    p.add_argument("--iters", type=int)
    p.add_argument("--batch-inst", type=int)
    p.add_argument("--n-traj", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--mb", type=int, help="số bước mỗi minibatch")
    p.add_argument("--clip", type=float)
    p.add_argument("--vclip", type=float, help="cắt giá trị V quanh V_old (0 = tắt)")
    p.add_argument("--vf-coef", type=float)
    p.add_argument("--ent", type=float, help="hệ số entropy ban đầu (giảm tuyến tính về 0)")
    p.add_argument("--gamma", type=float)
    p.add_argument("--gae-lambda", type=float)
    p.add_argument("--target-kl", type=float)
    p.add_argument("--grad-clip", type=float)
    p.add_argument("--d", type=int)
    p.add_argument("--layers", type=int)
    p.add_argument("--heads", type=int)
    p.add_argument("--ffn", type=int)
    p.add_argument("--init", type=str)
    p.add_argument("--out", type=str)
    p.add_argument("--save-every", type=int)
    p.add_argument("--eval-every", type=int)
    p.add_argument("--log-every", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda (mạng + cập nhật PPO chạy trên GPU; env vẫn trên CPU)")
    p.add_argument("--insert", action=argparse.BooleanOptionalAction,
                   help="dựng sortie bằng chèn rẻ nhất (--no-insert = nối cuối như bản cũ)")
    p.add_argument("--adv-norm", choices=["instance", "batch"], help="chuẩn hóa lợi thế theo instance / cả batch")
    p.add_argument("--size-weights", type=float, nargs="+", help="trọng số lấy mẫu mỗi kích thước (theo --sizes)")
    p.add_argument("--lr-sched", choices=["const", "cos"], help="lịch learning rate: hằng số / cosine giảm về lr*lr_min")
    p.add_argument("--lr-min", type=float, help="tỉ lệ lr cuối so với lr ban đầu (cho --lr-sched cos)")
    p.add_argument("--ent-min", type=float, help="sàn của hệ số entropy (c_H giảm tuyến tính từ ent về ent_min)")
    p.add_argument("--baseline", choices=["gae", "group"],
                   help="gae = lợi thế GAE từ critic; group = R(tau) - trung bình nhóm cùng lambda (kiểu POMO)")
    p.add_argument("--group", type=int, help="số quỹ đạo (phép D4 khác nhau) mỗi lambda khi --baseline group")
    p.add_argument("--val-count", type=int, help="số instance validation mỗi (kích thước, phân bố)")
    p.add_argument("--mb-mode", choices=["mixed", "lambda"],
                   help="mixed = minibatch trộn mọi lambda; lambda = mỗi minibatch một sở thích")
    p.add_argument("--cor-beta", type=float, help="COR trên chính sách: trọng số beta; 0 = tắt")
    p.add_argument("--cor-c", type=float, help="COR: ngưỡng xung đột c (độ cứng rho < c -> điều chuẩn)")
    p.add_argument("--cor-mb", type=int, help="COR: số bước tối đa của lambda_j mỗi lần đo")
    p.add_argument("--oadm-coef", type=float, help="OADM: trọng số mất mát động học tiềm ẩn; 0 = tắt")
    p.add_argument("--vf-detach", action=argparse.BooleanOptionalAction,
                   help="critic học trên đặc trưng detach (không kéo thân mạng chung). Mặc định: bật khi "
                        "--baseline group (critic không dùng cho lợi thế), tắt khi --baseline gae")
    p.add_argument("--feat", choices=list(FEAT_DIMS),
                   help="v1 = đặc trưng cũ (mặc định); v2 = thêm lợi ích/chi phí biên theo thang phần thưởng. "
                        "Với --init: lấy theo checkpoint")
    p.add_argument("--p-repair", type=float, help="tỉ lệ instance mỗi vòng huấn luyện bằng episode phá-xây (O2/O3)")
    p.add_argument("--repair-o3", type=float, help="trong episode phá-xây: tỉ lệ kiểu O3 (lai lộ trình), còn lại kiểu O2")
    p.add_argument("--repair-rho", type=float, nargs=2, help="tỉ lệ cung bị phá (kiểu O2)")
    p.add_argument("--repair-ls", type=int, help="số bước O4 làm tốt cha trước khi phá")
    p.add_argument("--val-repair", action=argparse.BooleanOptionalAction,
                   help="(cũ, không khuyến nghị: không tách được mạng học / mạng ngẫu nhiên trên S10-S20) "
                        "val_rep = ΔHV khi thêm con của O2 vào 6 cha yếu; lưu best_rep.pt")
    p.add_argument("--val-entry", action=argparse.BooleanOptionalAction,
                   help="val_ENTRY = tỉ lệ con O2/O3 vào được archive trưởng thành cố định; lưu best_entry.pt")
    p.add_argument("--entry-sizes", nargs="+", help="kích thước validation cho val_ENTRY")
    p.add_argument("--entry-count", type=int, help="số instance mỗi (kích thước, phân bố) cho val_ENTRY")
    p.add_argument("--entry-every", type=int, help="đánh giá val_ENTRY mỗi N vòng (và ở vòng cuối)")
    p.add_argument("--entry-destroy", choices=["arc", "sortie"], help="phép phá của các spec O2 trong val_ENTRY")
    p.add_argument("--workers", type=int, help="số tiến trình dựng cache val_ENTRY")
    p.set_defaults(**{"feat": None, "p_repair": 0.0, "repair_o3": 0.3, "repair_rho": [0.2, 0.4], "repair_ls": 20,
                      "val_repair": None, "val_entry": False, "entry_sizes": ["S30", "L100", "L200"],
                      "entry_count": 3, "entry_every": 25, "entry_destroy": "sortie", "workers": 4})
    p.set_defaults(**{"lr_sched": "const", "lr_min": 0.1, "ent_min": 0.0, "baseline": "gae", "group": 4,
                      "val_count": 1, "vf_detach": None, "mb_mode": "mixed", "cor_beta": 0.0, "cor_c": 0.25,
                      "cor_mb": 256, "oadm_coef": 0.0})
    p.set_defaults(**{"insert": True, "adv_norm": "instance", "size_weights": None, "data_dir": "ppo/data", "sizes": ["S10", "S20", "S30", "L100"], "count": 10,
                      "data_seed": 1000, "iters": 300, "batch_inst": 4, "n_traj": 32, "lr": 1e-4, "epochs": 4,
                      "mb": 512, "clip": 0.2, "vclip": 0.0, "vf_coef": 0.5, "ent": 0.01, "gamma": 1.0,
                      "gae_lambda": 0.95, "target_kl": 0.03, "grad_clip": 1.0, "d": 128, "layers": 3, "heads": 8,
                      "ffn": 512, "init": None, "out": "outputs/ppo/new", "save_every": 25,
                      "eval_every": 25, "log_every": 1, "seed": 0})
    cfg_path = None
    if "--config" in sys.argv:
        cfg_path = sys.argv[sys.argv.index("--config") + 1]
    p.set_defaults(**load_config("train", cfg_path))
    return p


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.vf_detach is None:
        args.vf_detach = args.baseline == "group"
    if args.val_repair is None:
        args.val_repair = args.p_repair > 0
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data_dir = rl_path(args.data_dir)
    args.out, args.init = rl_path(args.out), rl_path(args.init)
    train_files = gen_train_data(data_dir / "train", args.sizes, count=args.count, seed=args.data_seed)
    val_files = gen_train_data(data_dir / "val", args.sizes, count=args.val_count, seed=args.data_seed + 1000)
    print(f"train: {len(train_files)} instance, val: {len(val_files)} instance ({', '.join(args.sizes)})", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = {}

    def get(f):
        f = Path(f)
        if f not in cache:
            cache[f] = Instance(f)
        return cache[f]

    by_size = {sz: [f for f in train_files if Path(f).parent.name == f"N{sz[1:]}" and Path(f).parent.parent.name == sz[0]]
               for sz in args.sizes}

    def rel(f):
        return Path(f).resolve().relative_to(Path(data_dir).resolve()).as_posix()

    def absf(key):
        return Path(data_dir) / key
    # cache val_ENTRY: dựng song song, không dùng mạng, trước khi khởi tạo CUDA
    entry = {}
    if args.val_entry:
        e_files = gen_train_data(data_dir / "val", args.entry_sizes, count=args.entry_count, seed=args.data_seed + 1000)
        jobs = [(rel(f), str(f), {"seed": zlib.crc32(Path(f).name.encode()) % (2 ** 31), "gens": 10, "n_pop": 100,
                                   "n2": 40, "n3": 20, "vgen": 4, "destroy": args.entry_destroy,
                                   "crc": _rep.file_crc(f)}) for f in e_files]
        entry = {k: _rep.entry_state_in(v) for k, v in
                 _rep.load_or_build(out / "val_entry.pkl", _rep._entry_job, jobs, args.workers,
                                    log=lambda m: print(m, flush=True), what="val_ENTRY").items()}
    dev = _m.set_device(args.device)
    print(f"device={dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)
    val = [get(f) for f in val_files]

    if args.init:
        net, _ = PPONet.load(args.init)
        real = next((k for k, v in FEAT_DIMS.items() if v == (net.dyn_dim, net.glob_dim)), None)
        if args.feat is not None and args.feat != real:
            raise SystemExit(f"--feat {args.feat} không khớp checkpoint --init ({real}); bỏ --feat khi dùng --init")
        args.feat = real
    else:
        args.feat = args.feat or "v1"
        dd, gd = FEAT_DIMS[args.feat]
        net = PPONet(d=args.d, layers=args.layers, heads=args.heads, ffn=args.ffn, dyn_dim=dd, glob_dim=gd)
    net.to(dev)
    Env.INSERT = bool(args.insert)
    sw = np.array(args.size_weights if args.size_weights else [1.0] * len(args.sizes), dtype=float)
    if len(sw) != len(args.sizes):
        raise SystemExit("--size-weights phải có cùng số phần tử với --sizes")
    sw = sw / sw.sum()
    print(f"insert={Env.INSERT} adv_norm={args.adv_norm} size_weights={dict(zip(args.sizes, sw.round(3)))}", flush=True)
    print(f"lr={args.lr} sched={args.lr_sched} lr_min={args.lr_min} ent={args.ent}->{args.ent_min} "
          f"baseline={args.baseline}" + (f" group={args.group}" if args.baseline == "group" else "")
          + f" vf_detach={args.vf_detach}", flush=True)

    def pick():
        lst = by_size[args.sizes[int(rng.choice(len(args.sizes), p=sw))]]
        return lst[int(rng.integers(len(lst)))]

    trans = None
    if args.oadm_coef > 0:
        trans = Transition(net.d).to(dev)
        if args.init:
            ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
            if ck0.get("oadm"):
                trans.load_state_dict(ck0["oadm"])
    print(f"mb_mode={args.mb_mode} cor_beta={args.cor_beta} cor_c={args.cor_c} oadm_coef={args.oadm_coef}",
          flush=True)
    print(f"p_repair={args.p_repair} val_repair={args.val_repair} val_entry={args.val_entry} "
          f"feat={net.dyn_dim}/{net.glob_dim}", flush=True)
    opt = torch.optim.Adam(list(net.parameters()) + (list(trans.parameters()) if trans is not None else []),
                           lr=args.lr)
    log_path = out / "train_log.csv"
    new_log = not log_path.exists() or args.init is None
    log_f = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["it", "ret", "f1n", "f2n", "infeasible", "ent", "kl", "clip", "vloss", "gnorm", "val_hv", "t",
                      "val_ut", "rho", "cor_frac", "oadm", "val_rep", "val_entry", "val_hvg"])
    print(f"PPO: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M tham số -> {out}", flush=True)

    best, best_rep, best_entry = -1.0, -1.0, -1.0
    if not new_log:
        # tiếp tục chạy vào thư mục cũ (log được ghi nối): không để lần đánh giá đầu ghi đè best*.pt của lần trước
        for fn, key in (("best.pt", "val_hv"), ("best_rep.pt", "val_rep"), ("best_entry.pt", "val_entry")):
            if (out / fn).exists():
                v = torch.load(out / fn, map_location="cpu", weights_only=False).get(key)
                if v is not None:
                    if key == "val_hv":
                        best = float(v)
                    elif key == "val_rep":
                        best_rep = float(v)
                    else:
                        best_entry = float(v)
        print(f"tiếp tục: best val_HV={best:.4f} val_REP={best_rep:.5f} val_ENTRY={best_entry:.4f}", flush=True)
    vars_args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    t0 = time.time()
    for it in range(1, args.iters + 1):
        frac = (it - 1) / max(1, args.iters)
        c_h = args.ent_min + (args.ent - args.ent_min) * max(0.0, 1.0 - frac)
        if args.lr_sched == "cos":
            lr = args.lr * (args.lr_min + (1.0 - args.lr_min) * 0.5 * (1.0 + np.cos(np.pi * frac)))
            for gp in opt.param_groups:
                gp["lr"] = lr
        data, rets, f1n, f2n, infeas = [], [], [], [], []
        for _ in range(args.batch_inst):
            inst = get(pick())
            grp = args.group if args.baseline == "group" else 1
            if args.p_repair > 0 and rng.random() < args.p_repair:
                envs = collect_repair(net, inst, args.n_traj, rng, max(1, grp), args)
            else:
                envs = collect(net, inst, args.n_traj, rng, group=grp)
            gae(envs, args.gamma, args.gae_lambda)
            if args.baseline == "group":
                group_adv(envs)
            d = pack(inst, envs)
            if d is not None:
                data.append(d)
            for e in envs:
                rets.append(sum(s["r"] for s in e.traj))
                infeas.append(not e.feasible)
                if e.feasible:
                    o1, o2 = inst.P.normalize(*e.objectives())
                    f1n.append(1.0 - o1)
                    f2n.append(o2)
        if data:
            if args.adv_norm == "instance":
                for d in data:
                    d["adv"] = (d["adv"] - d["adv"].mean()) / (d["adv"].std() + 1e-8) if d["n"] > 1 else d["adv"] * 0
            else:
                allv = torch.cat([d["adv"] for d in data])
                m, s = allv.mean(), allv.std() + 1e-8
                for d in data:
                    d["adv"] = (d["adv"] - m) / s
            st = ppo_update(net, opt, data, args, c_h, rng, trans)
        else:
            st = {"pol": 0.0, "vloss": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0, "gnorm": 0.0, "ep": 0,
                  "rho": 0.0, "cor_frac": 0.0, "oadm": 0.0}
        val_hv = val_ut = val_rep = val_entry = val_hvg = None
        if (args.eval_every and it % args.eval_every == 0) or it == args.iters:
            val_hv, val_ut = evaluate(net, val)
            if args.val_repair:
                val_rep = evaluate_repair(net, val)
        by_entry = None
        if args.val_entry and ((args.entry_every and it % args.entry_every == 0) or it == args.iters):
            val_entry, val_hvg, by_entry = _rep.evaluate_entry(net, entry, {k: get(absf(k)) for k in entry})
        row = [it, np.mean(rets) if rets else 0.0, np.mean(f1n) if f1n else 0.0, np.mean(f2n) if f2n else 0.0,
               np.mean(infeas) if infeas else 0.0,
               st["ent"], st["kl"], st["clip"], st["vloss"], st["gnorm"],
               "" if val_hv is None else val_hv, time.time() - t0, "" if val_ut is None else val_ut,
               st["rho"], st["cor_frac"], st["oadm"], "" if val_rep is None else val_rep,
               "" if val_entry is None else val_entry, "" if val_hvg is None else val_hvg]
        log.writerow(row)
        log_f.flush()
        if it % args.log_every == 0 or it == 1 or val_hv is not None or val_entry is not None:
            msg = (f"[PPO] it {it}/{args.iters}  R={row[1]:.4f}  f1n={row[2]:.3f}  f2n={row[3]:.4f}  "
                   f"infeasible={row[4]:.3f}  ent={st['ent']:.3f}  kl={st['kl']:.4f}  clip={st['clip']:.3f}  "
                   f"vloss={st['vloss']:.5f}  gnorm={st['gnorm']:.2f}  ep={st['ep']}  t={row[11]:.0f}s")
            if args.cor_beta > 0:
                msg += f"  rho={st['rho']:.2f} cor={st['cor_frac']:.2f}"
            if trans is not None:
                msg += f"  oadm={st['oadm']:.3f}"
            if val_hv is not None:
                msg += f"  | val_HV={val_hv:.4f} val_UT={val_ut:.4f}"
                if val_rep is not None:
                    msg += f" val_REP={val_rep:.5f}"
            if val_entry is not None:
                msg += f"  | val_ENTRY={val_entry:.4f} val_HVG={val_hvg:.5f} {by_entry}"
            print(msg, flush=True)
        if val_hv is not None and val_hv > best:
            best = val_hv
            net.save(out / "best.pt", {"it": it, "val_hv": val_hv, "val_ut": val_ut, "val_rep": val_rep,
                                       "train_args": vars_args,
                                       "oadm": trans.state_dict() if trans is not None else None})
        if val_rep is not None and val_rep > best_rep:
            best_rep = val_rep
            net.save(out / "best_rep.pt", {"it": it, "val_hv": val_hv, "val_ut": val_ut, "val_rep": val_rep,
                                           "train_args": vars_args})
        if val_entry is not None and val_entry > best_entry:
            best_entry = val_entry
            net.save(out / "best_entry.pt", {"it": it, "val_entry": val_entry, "val_hvg": val_hvg,
                                             "val_entry_by": by_entry, "train_args": vars_args})
        if it % args.save_every == 0 or it == args.iters:
            net.save(out / "last.pt", {"it": it, "train_args": vars_args,
                                       "oadm": trans.state_dict() if trans is not None else None})
    log_f.close()
    msg = f"xong: best val_HV={best:.4f}"
    if args.val_entry:
        msg += f", best val_ENTRY={best_entry:.4f}"
    print(msg + f", checkpoint tại {out}", flush=True)
    return net


if __name__ == "__main__":
    main()
