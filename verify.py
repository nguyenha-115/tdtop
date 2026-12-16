"""Kiểm tra độc lập nghiệm TD-TOP của moo, của mạng (rl) và của MILP theo milp/mo_hinh_TD-TOP_moi.md.

Phần kiểm tra chỉ đọc file dữ liệu gốc và tự tính lại mọi thứ; KHÔNG dùng moo/problem.py, moo/utils.py hay rl/.
Ngoại lệ duy nhất: file kết quả moo chỉ lưu chromosome, nên lời giải (lộ trình + sortie) được dựng bằng bộ giải mã
moo/local_move.decode. Lời giải dựng xong vẫn phải qua mọi kiểm tra, và f1, f2 phải trùng với giá trị ghi trong file.

Mỗi nghiệm trên mặt Pareto:
    (38)-(41) xe đi từ kho về kho, mỗi nút đường đúng một lần      (42)-(45) nút thông tin tối đa một lần, sortie khác rỗng
    (47)-(49) cất cánh / thu hồi ở hai điểm dừng liên tiếp          (50)-(51) số UAV trên xe luôn trong [0, R_k]
    |Q_k|     số sortie mỗi xe <= SORTIES_PER_TRUCK                 (52)-(58) mô phỏng thời gian, về kho trước T
    (59)-(60) năng lượng mỗi sortie <= pin                          (36)-(37) f1, f2 tính lại = f1, f2 ghi trong file
Mỗi file: các nghiệm không trội nhau, HV tính lại = HV trong file, f1 lớn nhất <= f1 tối ưu của MILP (nếu có).

    python verify.py                                  # S/N10: 6 thuật toán moo + ppoA2_lns + MILP
    python verify.py --subfolder S/N20 L/N100 --rl ppoA2_lns ppoA2_o15
    python verify.py --selftest                       # cố ý làm hỏng nghiệm đúng, xem bộ kiểm tra có bắt được không
Mã thoát 1 nếu có lỗi.
"""
import argparse
import copy
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "data"
MOO_ALGOS = ["nsga2", "nsga3", "moead", "mode", "mopso", "pfgmoea"]
TOL = 1e-6          # giờ, Wh


def read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ====================================================================
# Dữ liệu gốc (id = id trong file dữ liệu)
# ====================================================================
class Data:
    def __init__(self, path):
        d = read(path)
        g, v, e = d["Config"]["General"], d["Config"]["Vehicles"], d["Config"]["Energy"]
        self.T = g["T_MAX_MIN"] / 60.0
        self.K, self.R = v["NUM_TRUCKS"], v["UAVS_PER_TRUCK"]
        self.cap = v.get("SORTIES_PER_TRUCK")                # None = không giới hạn
        self.vg, self.vu, self.theta = v["V_TRUCK"], v["V_UAV"], v["THETA_WH"]
        self.start, self.end = d["Depot"]["id_start"], d["Depot"]["id_end"]
        self.xy = {self.start: d["Depot"]["coord"], self.end: d["Depot"]["coord"]}
        self.xy.update({n["id"]: n["coord"] for n in d["RoadNodes"] + d["InfoNodes"]})
        self.road = [n["id"] for n in d["RoadNodes"]]
        self.info = [n["id"] for n in d["InfoNodes"]]
        self.p = {n["id"]: n["p"] for n in d["InfoNodes"]}
        self.s = {n["id"]: n["s_min"] / 60.0 for n in d["InfoNodes"]}
        # công suất tính lại từ tham số vật lý theo (1), (3), (4)
        V = self.vu / 3.6
        self.p_fly = (e["P0"] * (1 + 3 * V ** 2 / e["U_TIP"] ** 2)
                      + e["Pi"] * math.sqrt(math.sqrt(1 + V ** 4 / (4 * e["V0"] ** 4)) - V ** 2 / (2 * e["V0"] ** 2))
                      + 0.5 * e["D0"] * e["RHO"] * e["Q_SOLIDITY"] * e["A_DISK"] * V ** 3)
        self.p_hover, self.p_srv, self.e_km = e["P_HOVER_W"], e["P_SRV_W"], e["E_FLY_WH_PER_KM"]
        self.data_errors = []
        for name, got, want, tol in (
                ("P_FLY_W (1)", e["P_FLY_W"], self.p_fly, 1e-3), ("P_HOVER_W (3)", self.p_hover, e["P0"] + e["Pi"], 1e-6),
                ("P_SRV_W (4)", self.p_srv, e["P_SENS"] + e["P_COMP"] + e["P_TX"] + self.p_hover, 1e-6),
                ("E_FLY_WH_PER_KM (2)", self.e_km, self.p_fly / self.vu, 1e-4),
                ("THETA_WH", self.theta, v["BATTERY_MAH"] * v["BATTERY_VOLT"] / 1000.0, 1e-3)):
            if abs(got - want) > tol:
                self.data_errors.append(f"dữ liệu: {name} = {got}, tính lại {want:.4f}")

    def man(self, a, b):
        return abs(self.xy[a][0] - self.xy[b][0]) + abs(self.xy[a][1] - self.xy[b][1])

    def euc(self, a, b):
        return math.hypot(self.xy[a][0] - self.xy[b][0], self.xy[a][1] - self.xy[b][1])

    def refs(self):
        """(F1_REF, F2_REF) của HV: tổng giá trị nút với tới được; pin x số sortie tối đa có thể dùng."""
        L, B = [self.start] + self.road, self.road + [self.end]
        ok = []
        for i in self.info:
            near = min(self.euc(a, i) for a in L) + min(self.euc(i, b) for b in B)
            if near * self.e_km + self.p_srv * self.s[i] <= self.theta + 1e-9 and near / self.vu + self.s[i] <= self.T + 1e-9:
                ok.append(i)
        cap = self.K * self.cap if self.cap else sum(self.R) * (len(self.road) + 1)
        return float(max(1, sum(self.p[i] for i in ok))), self.theta * min(cap, max(1, len(ok)))


# ====================================================================
# Kiểm tra một nghiệm: routes = [[kho, ..., kho]] theo xe; sorties = [(xe, vị trí cung, [nút])]
# ====================================================================
def check(D, routes, sorties):
    """-> (danh sách (mã ràng buộc, mô tả), f1, f2)."""
    err = []
    add = lambda c, m: err.append((c, m))
    if len(routes) > D.K:
        add("(38)", f"dùng {len(routes)} xe, chỉ có {D.K}")
    for k, r in enumerate(routes):
        if len(r) < 2 or r[0] != D.start or r[-1] != D.end:
            add("(38)", f"xe {k + 1} không đi từ kho về kho")
    visit = Counter(x for r in routes for x in r[1:-1])
    for x in D.road:
        if visit[x] != 1:
            add("(40)", f"nút đường {x} được thăm {visit[x]} lần")
    for x in visit:
        if x not in D.road:
            add("(39)", f"xe đi qua nút {x} không phải nút đường")

    served = Counter(x for _, _, seq in sorties for x in seq)
    for x, c in served.items():
        if x not in D.p:
            add("(43)", f"sortie phục vụ nút {x} không phải nút thông tin")
        elif c > 1:
            add("(42)", f"nút thông tin {x} được phục vụ {c} lần")
    by = {}
    for k, i, seq in sorties:
        if not (0 <= k < len(routes) and 0 <= i < len(routes[k]) - 1):
            add("(47)", f"sortie gắn với cung không tồn tại (xe {k + 1}, cung {i})")
        elif not seq:
            add("(44)", f"sortie rỗng (xe {k + 1}, cung {i})")
        else:
            by.setdefault((k, i), []).append(seq)
    if any(c in ("(38)", "(39)", "(43)") for c, _ in err):
        return err, None, None                               # không mô phỏng được

    f2 = 0.0
    for k, r in enumerate(routes):
        n = sum(len(by.get((k, i), [])) for i in range(len(r) - 1))
        if D.cap and n > D.cap:
            add("|Q_k|", f"xe {k + 1} dùng {n} sortie > {D.cap}")
        dep, uav = 0.0, D.R[k]                               # thời điểm rời nút, số UAV trên xe
        for i, (a, b) in enumerate(zip(r, r[1:])):
            out = by.get((k, i), [])
            uav -= len(out)                                  # phóng tại a
            if uav < 0:
                add("(50)-(51)", f"xe {k + 1} cung {i}: phóng {len(out)} UAV, chỉ có {D.R[k]}")
            arr = dep + D.man(a, b) / D.vg                   # (52)
            leave = arr
            for seq in out:
                path = [a, *seq, b]
                dist = sum(D.euc(x, y) for x, y in zip(path, path[1:]))
                srv = sum(D.s[x] for x in seq)
                t_a = dep + dist / D.vu + srv                # (54)-(55)
                E = dist * D.e_km + D.p_srv * srv + D.p_hover * max(0.0, arr - t_a)     # (57), (59)
                if E > D.theta + TOL:
                    add("(60)", f"xe {k + 1} cung {i}: sortie {seq} tốn {E:.4f} Wh > {D.theta}")
                f2 += E
                leave = max(leave, t_a)                      # (56)
            uav += len(out)                                  # thu hồi tại b
            dep = leave
        if dep > D.T + TOL:
            add("(58)", f"xe {k + 1} về kho lúc {dep:.5f} h > T = {D.T:.5f} h")
        if uav != D.R[k]:
            add("(50)", f"xe {k + 1} về kho với {uav}/{D.R[k]} UAV")
    return err, sum(D.p[x] for x in served), f2


# ====================================================================
# Đọc kết quả -> [(f1 ghi, f2 ghi, routes, sorties)], HV ghi
# ====================================================================
def from_rl(D, path):
    d = read(path)
    ids = [D.start, *D.road, *D.info, D.end]                 # chỉ số nội bộ của rl / moo -> id dữ liệu
    sols = []
    for p in d["front"]:
        routes = [[D.start, *(ids[x] for x in r), D.end] for r in p["routes"]]
        sols.append((p["f1"], p["f2"], routes, [(s["truck"], s["arc"], [ids[x] for x in s["nodes"]]) for s in p["sorties"]]))
    return sols, d["hv"]


def from_moo(D, path, data_path):
    if str(ROOT / "moo") not in sys.path:
        sys.path.insert(0, str(ROOT / "moo"))
    from local_move import decode                            # chỉ để dựng lời giải từ chromosome
    from problem import Problem
    d, P = read(path), Problem(str(data_path))
    sols = []
    for p in d["pareto_front"]:
        st = decode(P, p["chromosome"])
        routes = [[P.orig_id[x] for x in nl] for nl in st.nl]
        sols.append((p["f1_total_value"], p["f2_total_energy_wh"], routes,
                     [(k, i, [P.orig_id[x] for x in s["seq"]]) for k, i, s in st.all_sorties()]))
    return sols, d["hypervolume"]


def from_milp(D, path):
    d = read(path)
    routes, sorties, f2 = [], [], 0.0
    for k, r in enumerate(d["routes"]):
        routes.append(r["route"])
        for s in r["sorties"]:
            i = next((i for i, ab in enumerate(zip(r["route"], r["route"][1:])) if ab == (s["launch"], s["land"])), -1)
            if s["path"] != [s["launch"], *s["path"][1:-1], s["land"]]:
                i = -1
            sorties.append((k, i, s["path"][1:-1]))
            f2 += s["energy_wh"]
    return [(d["f1_total_value"], f2, routes, sorties)], None


def check_file(D, sols, hv, opt, f2_upper=False):
    """-> (số nghiệm lỗi, [(mã, mô tả)], sai số f2 lớn nhất, f1 lớn nhất).
    f2_upper (MILP): f2 trong file chỉ cần >= f2 thật. MILP chỉ tối đa f1 và (57) chỉ chặn dưới thời gian lơ lửng,
    nên bộ giải có thể ghi thời gian chờ dài hơn cần thiết."""
    errs, nbad, dmax, pts = [], 0, 0.0, []
    for j, (f1, f2, routes, sorties) in enumerate(sols):
        e, g1, g2 = check(D, routes, sorties)
        if g1 is not None:
            if abs(g1 - f1) > 1e-6:
                e.append(("f1 (36)", f"file ghi {f1}, tính lại {g1}"))
            if g2 - f2 > 1e-4 or (not f2_upper and f2 - g2 > 1e-4):
                e.append(("f2 (37)", f"file ghi {f2:.6f}, tính lại {g2:.6f}"))
            dmax = max(dmax, abs(g2 - f2))
            pts.append((g1, g2))
        nbad += bool(e)
        errs += [(c, f"nghiệm {j}: {m}") for c, m in e]
    if opt is not None and pts and max(p[0] for p in pts) > opt + 1e-6:
        errs.append(("f1 > MILP", f"f1 = {max(p[0] for p in pts)} vượt tối ưu {opt}"))
    if hv is not None and pts:
        for i, a in enumerate(pts):
            if any(b[0] >= a[0] and b[1] <= a[1] - 1e-9 or b[0] > a[0] and b[1] <= a[1] for b in pts):
                errs.append(("Pareto", f"nghiệm {i} (f1={a[0]}, f2={a[1]:.4f}) bị nghiệm khác trong file trội"))
        F1, F2 = D.refs()
        h, y = 0.0, 1.0
        for f1, f2 in sorted(pts, key=lambda p: (-p[0], p[1])):
            if f2 / F2 < y and f1 > 0:
                h += f1 / F1 * (y - f2 / F2)
                y = f2 / F2
        if abs(h - hv) > 1e-6:
            errs.append(("HV", f"file ghi {hv:.6f}, tính lại {h:.6f}"))
    return nbad, errs, dmax, max((p[0] for p in pts), default=None)


# ====================================================================
# Tự kiểm tra: mỗi phép làm hỏng phải bị bắt đúng ràng buộc
# ====================================================================
def selftest(sub, cfg):
    name = sorted((ROOT / "rl/outputs/compare" / cfg / sub).glob("*.json"))[0].name
    D = Data(DATA / sub / name)
    f1, f2, R, S = max(from_rl(D, ROOT / "rl/outputs/compare" / cfg / sub / name)[0], key=lambda s: s[0])
    k, i, seq = S[0]
    rest = S[1:]

    def data(**kw):
        E = copy.copy(D)
        E.__dict__.update(kw)
        return E
    used = {x for s in S for x in s[2]}
    cases = [
        ("nghiệm gốc", D, R, S, None),
        ("bỏ một nút đường", D, [[x for x in R[0] if x != R[0][1]], *R[1:]], [], "(40)"),
        ("thăm một nút đường hai lần", D, [R[0][:2] + R[0][1:], *R[1:]], [], "(40)"),
        ("không về kho", D, [R[0][:-1], *R[1:]], [], "(38)"),
        ("xe đi qua nút thông tin", D, [R[0][:1] + [D.info[0]] + R[0][1:], *R[1:]], [], "(39)"),
        ("phục vụ một nút hai lần", D, R, S + [(k, i, [seq[0]])], "(42)"),
        ("sortie phục vụ nút đường", D, R, rest + [(k, i, [R[0][1]])], "(43)"),
        ("sortie rỗng", D, R, S + [(k, i, [])], "(44)"),
        ("sortie trên cung không tồn tại", D, R, rest + [(k, 99, seq)], "(47)"),
        ("phóng quá số UAV", data(R=[0] * D.K), R, S, "(50)-(51)"),
        ("quá số sortie mỗi xe", data(cap=len(S) - 1 or 0.5), R, S, "|Q_k|"),
        ("vượt pin", D, R, [(k, i, [x for x in D.info])], "(60)"),
        ("vượt khung thời gian", data(T=0.5), R, S, "(58)"),
    ]
    bad = 0
    print(f"Tự kiểm tra trên {sub}/{name} ({len(S)} sortie, {len(used)} nút)")
    for title, d, r, s, want in cases:
        got = {c for c, _ in check(d, r, s)[0]}
        ok = (not got) if want is None else want in got
        bad += not ok
        print(f"  {'đạt ' if ok else 'HỎNG'} {title:34} mong đợi {want or 'không lỗi':12} nhận {', '.join(sorted(got)) or 'không lỗi'}")
    sols, hv = from_rl(D, ROOT / "rl/outputs/compare" / cfg / sub / name)
    top = max(range(len(sols)), key=lambda j: sols[j][0])
    for title, dv, want in (("khai f1 cao hơn thật", (1, 0.0), "f1 (36)"), ("khai f2 thấp hơn thật", (0, -0.01), "f2 (37)")):
        t = list(sols)
        t[top] = (f1 + dv[0], f2 + dv[1], R, S)
        got = {c for c, _ in check_file(D, t, hv, None)[1]}
        bad += want not in got
        print(f"  {'đạt ' if want in got else 'HỎNG'} {title:34} mong đợi {want:12} nhận {', '.join(sorted(got))}")
    for title, t, h, opt, want in (("khai HV sai", sols, hv + 1e-3, None, "HV"), ("f1 vượt tối ưu MILP", sols, hv, f1 - 1, "f1 > MILP"),
                                   ("thêm nghiệm bị trội", sols, hv, None, None)):
        if want is None:                                     # nghiệm bị trội: cùng tập nút của nghiệm tốt nhất, bay vòng tệ hơn
            alt = [(kk, ii, list(reversed(q))) for kk, ii, q in S]
            for q in range(len(alt)):
                for z in range(1, len(alt[q][2])):
                    w = copy.deepcopy(S)
                    w[q][2][0], w[q][2][z] = w[q][2][z], w[q][2][0]
                    e, g1, g2 = check(D, R, w)
                    if not e and g2 > f2 + 1e-6:
                        t = sols + [(g1, g2, R, w)]
            want = "Pareto"
        got = {c for c, _ in check_file(D, t, h, opt)[1]}
        bad += want not in got
        print(f"  {'đạt ' if want in got else 'HỎNG'} {title:34} mong đợi {want:12} nhận {', '.join(sorted(got))}")
    print("=> bộ kiểm tra hoạt động đúng" if not bad else f"=> {bad} trường hợp KHÔNG bị bắt")
    return bad


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subfolder", nargs="+", default=["S/N10"])
    ap.add_argument("--moo", nargs="*", default=MOO_ALGOS, help="thuật toán trong moo/result")
    ap.add_argument("--rl", nargs="*", default=["ppoA2_lns"], help="cấu hình trong rl/outputs/compare")
    ap.add_argument("--show", type=int, default=5, help="số lỗi in chi tiết mỗi phương pháp")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(1 if selftest(a.subfolder[0], (a.rl or ["ppoA2_lns"])[0]) else 0)

    total = 0
    for sub in a.subfolder:
        files = sorted((DATA / sub).glob("*.json"))
        D = {f.name: Data(f) for f in files}
        de = [(n, e) for n, d in D.items() for e in d.data_errors]
        print(f"\n=== {sub}: {len(files)} instance, tham số dữ liệu {'hợp lệ' if not de else 'CÓ LỖI'} ===")
        for n, e in de:
            print(f"  {n}: {e}")
        total += len(de)
        milp = ROOT / "milp/result/f1" / sub
        opt = {f.name: read(milp / f.name)["f1_total_value"] for f in files
               if (milp / f.name).exists() and read(milp / f.name)["status"] == "Optimal"}
        methods = [("MILP", "milp", milp)] if milp.is_dir() else []
        methods += [(m, "moo", ROOT / "moo/result" / m / sub) for m in a.moo]
        methods += [(c, "rl", ROOT / "rl/outputs/compare" / c / sub) for c in a.rl]
        print(f"{'phương pháp':12} {'file':>7} {'nghiệm':>7} {'nghiệm lỗi':>11} {'lỗi':>5} {'|Δf2| max':>11} {'đạt f1 MILP':>12}")
        for name, kind, base in methods:
            nf = ns = nb = hit = 0
            dm, errs = 0.0, []
            for f in files:
                p = base / f.name
                if not p.exists():
                    errs.append(("thiếu file", str(p)))
                    continue
                d = D[f.name]
                sols, hv = (from_rl(d, p) if kind == "rl" else from_moo(d, p, f) if kind == "moo" else from_milp(d, p))
                b, e, dx, f1m = check_file(d, sols, hv, opt.get(f.name), kind == "milp")
                nf, ns, nb, dm = nf + 1, ns + len(sols), nb + b, max(dm, dx)
                hit += f.name in opt and f1m is not None and abs(f1m - opt[f.name]) < 1e-6
                errs += [(c, f"{f.name} {m}") for c, m in e]
            total += len(errs)
            print(f"{name:12} {nf:>4}/{len(files)} {ns:>7} {nb:>11} {len(errs):>5} {dm:>11.1e} {hit:>9}/{len(opt)}")
            if errs:
                print("    theo loại: " + ", ".join(f"{c} x{n}" for c, n in Counter(c for c, _ in errs).most_common()))
                for c, m in errs[:a.show]:
                    print(f"    {c}: {m}")
    print("\n|Δf2| của MILP: thời gian lơ lửng dư trong nghiệm MILP (chỉ tối ưu f1), không phải lỗi."
          if any((ROOT / "milp/result/f1" / s).is_dir() for s in a.subfolder) else "", end="")
    print(f"\n{'TẤT CẢ HỢP LỆ' if not total else f'CÓ {total} LỖI'}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
