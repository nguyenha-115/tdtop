# Mạng chính sách PPO cho MTD-TOP 


| File | Vai trò |
|---|---|
| [ppo/common.py](ppo/common.py) | Nạp bài toán (`Instance`), đặc trưng tĩnh, phép D4, sinh dữ liệu train/val, HV, lọc không trội |
| [ppo/env.py](ppo/env.py) | Môi trường MDP: hai giai đoạn, mask, phần thưởng, quan sát, teacher forcing |
| [ppo/model.py](ppo/model.py) | Mạng `PPONet` (encoder – ngữ cảnh – actor con trỏ – critic – adapter), `collate`, `rollout` |
| [ppo/train.py](ppo/train.py) | Vòng huấn luyện PPO: thu thập, GAE, PPO-clip, đánh giá HV |
| [ppo/solve.py](ppo/solve.py) | Giải instance bằng PPO + NSGA-II |
| [ppo/nsga_ctx.py](ppo/nsga_ctx.py) | Cắm PPO vào NSGA-II, thích nghi online adapter (kiểu EAS) |

---

## 1. Mô hình hóa bài toán thành MDP

Một tập (episode) dựng một lời giải TD-TOP hoàn chỉnh, mỗi bước một quyết định. Chính sách nhận thêm vector sở thích λ = (w1, w2), với w1 + w2 = 1. Nhờ vậy một mạng duy nhất sinh được cả mặt Pareto.

### 1.1 Đánh số nút và không gian hành động chung

- Nút: `0` = kho xuất phát, `1..R` = nút đường (xe tải), `R+1..R+I` = nút thông tin (UAV), `end` = kho cuối. Tổng cộng `n` nút.
- Hành động là một chỉ số trong `{0, …, n-1} ∪ {SPEC0 = n, SPEC1 = n+1}`, tức **n + 2 hành động**:

| Hành động | Giai đoạn 1 (lộ trình xe tải) | Giai đoạn 2 (sortie UAV) |
|---|---|---|
| `j < n` | xe hiện tại đi tới nút đường `j` | thêm nút thông tin `j` vào sortie đang mở |
| `SPEC0 = n` | kết thúc xe hiện tại, sang xe sau | **STOP**: đóng sortie đang mở |
| `SPEC1 = n+1` | (không dùng) | **NEXT_ARC**: sang cung kế tiếp (chỉ khi sortie đang mở rỗng) |

### 1.2 Giai đoạn 1: lộ trình xe tải

- Lần lượt chọn các nút đường cho từng xe sao cho tổng thời gian quay về kho không vượt quá T. 
- chọn SPEC0 để chuyển sang xe kế tiếp (xe cuối buộc phải thăm hết các nút đường còn lại)
- **Ngõ cụt** xảy ra khi xe cuối không còn hành động hợp lệ. Khi đó `_repair` chèn rẻ nhất mọi nút còn lại vào lộ trình, có thể vi phạm T, và đặt cờ `repaired`.

### 1.3 Giai đoạn 2: sortie UAV

- Duyệt lần lượt các cung `(k, idx)` trên lộ trình của những xe có UAV (`R[k] > 0`, `cap[k] > 0`). Trên mỗi cung, xe được xây tối đa `R[k]` sortie, và tổng số sortie của xe không quá `cap[k] = |Q_k|`.
- Thêm nút thông tin `j` vào sortie đang mở (đi từ nút cuối `l` của sortie, hoặc từ đầu cung `a`, rồi về cuối cung `b`):
  - thời gian bay `F = Fp + ut[l, j] + sv[j] + ut[j, b]`
  - năng lượng `E = Efp + ee[l, j] + ee[j, b] + p_srv·(Σsv + sv[j]) + p_hover·max(0, tG − F)`
  - mask: `j` còn chưa phục vụ, `E ≤ θ` (dung lượng pin), và thời gian dùng của xe sau khi chờ UAV vẫn `≤ T`.
- `STOP` hợp lệ khi sortie đang mở có ít nhất một nút. `NEXT_ARC` hợp lệ khi sortie đang mở rỗng.
- Tập kết thúc khi duyệt hết cung hoặc không còn nút thông tin nào để phục vụ.

### 1.4 Bước tự động

Trong `_advance`, bước nào **chỉ có đúng một hành động hợp lệ** thì được áp dụng tự động. Bước đó không hỏi mạng và không ghi vào quỹ đạo. Phần thưởng của nó được cộng dồn vào bước quyết định thật gần nhất trước đó. Vì vậy quỹ đạo chỉ gồm những quyết định có ít nhất hai lựa chọn.

---

## 2. Biểu diễn trạng thái (đầu vào của mạng)

### 2.1 Đặc trưng tĩnh của nút:

| Chỉ số | Đặc trưng |
|---|---|
| 0–1 | tọa độ tương đối so với kho, chuẩn hóa về [−1, 1] (kho nằm ở gốc) |
| 2–5 | one-hot loại nút: `depot_start`, `road`, `info`, `depot_end` |
| 6 | lợi nhuận / lợi nhuận lớn nhất |
| 7 | thời gian phục vụ / T × 10 |
| 8 | năng lượng của sortie đơn tới nút / θ (cắt ở 2; nút UAV không với tới được = 2) |
| 9 | thời gian bay UAV từ kho / T × 10 |
| 10 | thời gian xe tải từ kho / T |
| 11 | cờ nút thông tin UAV với tới được (`reach`) |

mỗi node được biểu diễn bằng 12 đặc trưng tĩnh -> tăng cường qua D4 tạo thành tensor [8,n,12]. Đi qua lớp chiếu Linear(12 → d), TransformerEncoder 3 lớp (pre-norm) và LayerNorm(d) để sinh nhúng nút H [8, n, d] (chỉ tính một lần cho mỗi instance).

### 2.2 Đặc trưng động theo nút

| Chỉ số | Giai đoạn 1 | Giai đoạn 2 |
|---|---|---|
| 0 | chưa thăm | còn chưa phục vụ|
| 1 | tt[cur, j] / T: thời gian xe từ vị trí hiện tại tới nút | ut[cur, j] / T × 10: thời gian bay drone từ nút cuối của chuyến bay tới nút |
| 2 | (t + tt[cur, j] + tt[j, end]) / T, tức thời gian nếu đi qua j rồi về kho | E(j) / θ (cắt [0, 2]) |
| 3 | 0 | phần thời gian xe tăng thêm / slack còn lại (cắt [0, 2]) |
| 4 | mask hợp lệ | mask hợp lệ |
| 5 | đã thăm | nút thông tin đã phục vụ |

### 2.3 Đặc trưng toàn cục

| Chỉ số | Ý nghĩa |
|---|---|
| 0 | cờ giai đoạn (0 = GĐ1, 1 = GĐ2) |
| 1 | chỉ số xe k / số xe |
| 2 | thời gian đã dùng của xe / T |
| 3 | tiến độ duyệt cung (GĐ2) |
| 4 | số sortie đã xây trên cung / R[k] |
| 5 | số sortie của xe / cap[k] |
| 6 | độ dài sortie đang mở / 5 |
| 7 | năng lượng của sortie đang mở / θ |
| 8 | tổng lợi nhuận còn khai thác được / F1_REF |
| 9 | tỉ lệ nút đường chưa thăm (GĐ1) |
| **10–11** | **λ = (w1, w2)**, đồng thời là đầu vào của adapter |

## 3. Kiến trúc mạng PPONet

Siêu tham số mặc định: `d = 128`, `layers = 3`, `heads = 8`, `ffn = 512`, `C = 10`. Tổng khoảng **0,91 triệu tham số**, trong đó adapter khoảng 66 nghìn.

```
static [8, n, 12] ──Linear──► TransformerEncoder (3 lớp, pre-norm) ──LayerNorm──► H [8, n, d]   (1 lần / instance)

với mỗi quan sát trong batch B:
  Ha = H[aug]                                         [B, n, d]
  se = Emb_stage(stage)                               [B, d]
  keys = concat( Ha + W_dyn·dyn ,  spec + se )        [B, n+2, d]     (2 khóa đặc biệt học được)
  c = MLP_ctx( [mean Ha, Ha[cur], Ha[a], Ha[b], MLP_glob(glob) + se] )   [B, d]
  g = MHA_glimpse(query = c, keys, keys, mask)         [B, d]
  V = MLP_value([c, g])                               (critic, KHÔNG qua adapter)
  g' = Adapter(g, λ)
  u_j = C · tanh( (W_q g')·(W_k key_j) / √d )
  log π(·|s, λ) = log_softmax( u masked với −1e9 )
```

### 3.1 Encoder 
2.1
- nhúng đặc trưng tĩnh.
- 3 lớp `TransformerEncoderLayer(d, 8 head, ffn 512, dropout 0, norm_first=True)`, tức attention toàn cục giữa mọi nút.
- LayerNorm(d) ở đầu ra, vì kiến trúc pre-norm cần chuẩn hóa cuối.
- Chỉ phụ thuộc dữ liệu tĩnh, nên được tính **một lần cho mỗi instance** và dùng lại suốt quá trình giải mã. Khi huấn luyện, encoder được chạy lại có gradient ở mỗi minibatch.

### 3.2 Khóa (keys): n + 2 token

- **Token nút**: `Ha + dyn_proj(dyn)`, với `dyn_proj = Linear(6 → d)`. Đặc trưng động được cộng vào biểu diễn tĩnh nên trạng thái hiện thời được phản ánh mà không phải chạy lại encoder.
- **Hai token đặc biệt** cho `SPEC0` / `SPEC1`: tham số học được `spec ∈ [2, d]` (khởi tạo ~ N(0, 0.1²)) cộng với embedding giai đoạn `se`. Nhờ vậy cùng một token mang hai nghĩa khác nhau ở hai giai đoạn (kết thúc xe / STOP, và NEXT_ARC).

### 3.3 Ngữ cảnh (context)

Năm vector được ghép lại thành `5d` rồi đi qua `ctx = Linear(5d → d) – ReLU – Linear(d → d)`:

1. `mean(Ha)`: biểu diễn toàn đồ thị.
2. `Ha[cur]`: nút hiện tại.
3. `Ha[a]`, 4. `Ha[b]`: hai đầu cung (GĐ2) hoặc vị trí xe và kho cuối (GĐ1).
5. `glob_proj(glob) + se`, với `glob_proj = Linear(12 → d) – ReLU – Linear(d → d)`, mã hóa trạng thái toàn cục **và λ**.

`stage = Embedding(2, d)` dùng chung cho ngữ cảnh và token đặc biệt.

### 3.4 Actor (con trỏ có glimpse)

- **Glimpse**: `MultiheadAttention(d, 8 head)` với query là `c` và key/value là `n + 2` token. Token bị mask bị loại bằng `key_padding_mask = ~mask`. Kết quả là vector `g` tổng hợp thông tin từ các hành động hợp lệ.
- **Adapter** (mục 3.6) biến đổi `g` thành `g'`.
- **Con trỏ**: `u_j = C · tanh(⟨W_q g', W_k key_j⟩ / √d)`, với `W_q`, `W_k` là `Linear(d → d)` không bias, và `C = 10` giới hạn logit trong [−10, 10] để tránh chính sách quá tất định.
- Hành động không hợp lệ bị gán logit `−1e9`, rồi lấy `log_softmax` để được `log π(a | s, λ)` trên n + 2 hành động.

### 3.5 Critic

`value = Linear(2d → d) – ReLU – Linear(d → 1)` trên `[c, g]`, cho ra `V(s, λ)`. Critic **dùng chung thân mạng** (encoder, ngữ cảnh, glimpse) với actor, nhưng **lấy `g` trước adapter**. Vì vậy khi tinh chỉnh adapter, critic không bị ảnh hưởng.

### 3.6 Adapter có điều kiện λ (kiểu EAS-Lay + FiLM)

```
z      = ReLU(Linear(2 → h)(λ))
γ, β   = Linear(h → 2h)(z).chunk(2)
h_     = ReLU( fc1(g) · (1 + γ) + β )        # FiLM điều biến theo λ
g'     = g + fc2(h_)                          # residual
```

- `fc2` được **khởi tạo bằng 0**, nên lúc đầu adapter là hàm đồng nhất (`g' = g`). Checkpoint cũ chưa có adapter vẫn nạp được (`load` với `strict=False`, chỉ bỏ qua khóa `adapter.*`) và cho đầu ra y hệt.
- `reset()` khởi tạo lại với seed cố định 12345 bên trong `fork_rng`, nên không làm lệch chuỗi ngẫu nhiên của các lần lấy mẫu sau.
- Adapter là phần duy nhất được tinh chỉnh online theo từng instance khi chạy NSGA-II (mục 5.3).

### 3.7 Giải mã song song (`rollout`)

Nhiều `Env` của cùng một instance chạy đồng thời, dùng chung `H`. Ở mỗi vòng, các env chưa xong được gom thành khối `chunk` (mặc định 512 khi train, 1024 khi solve), qua mạng một lần, rồi mỗi env chọn hành động:
- **tham lam**: `argmax log π`;
- **lấy mẫu**: `multinomial(π)`.

Mỗi env ghi lại `(obs, act, logp, value, r)` nếu `record=True`.

---

## 4. Hàm thưởng theo λ

Phần thưởng **dày** (theo từng bước), là tổng có trọng số của hai mục tiêu đã chuẩn hóa:

```
r = w1 · ΔProfit / F1_REF  −  w2 · ΔEnergy / F2_REF
```

- **Thêm nút thông tin j** vào sortie: `+ w1 · profit[j] / f1_ref`.
- **STOP**: tính chính xác năng lượng sortie bằng `sortie_metrics` (bay + phục vụ + treo chờ), gắn vào `State`, và nhận `− w2 · E / f2_ref`.
- **Lời giải không khả thi** sau giai đoạn 1: thêm `−INFEASIBLE_PENALTY = −1` rồi kết thúc.
- Các bước của giai đoạn 1 có thưởng 0. Giá trị của lộ trình xe chỉ thể hiện qua lợi nhuận và năng lượng của sortie sau đó, và được truyền ngược bằng GAE với γ = 1.

Tổng phần thưởng của một tập bằng `w1·f1/F1_REF − w2·f2/F2_REF`, tức **scalar hóa tuyến tính** của hai mục tiêu. Về lý thuyết nó chỉ nhắm tới các điểm Pareto nằm trên bao lồi. Trên thực tế, chính sách gần đúng cộng với lấy mẫu vẫn sinh được nhiều điểm không lồi, và kho Pareto (archive) giữ lại các điểm đó.

Mục tiêu chuẩn hóa dùng để đo HV giống phía `moo`: `o1 = 1 − f1/F1_REF`, `o2 = f2/F2_REF`, cả hai đều cực tiểu, điểm tham chiếu (1, 1).

---

## 5. Huấn luyện PPO và sử dụng chính sách trong NSGA-II

### 5.1 Dữ liệu

- Sinh bằng bộ sinh chính thức `data/data.py` với **seed ≥ 1000**, không trùng bộ test (seed 42–46).
- Train: cỡ `S10, S20, S30, L100` × phân bố `R, C, RC` × `count = 10` instance, tức 120 instance.
- Validation: 1 instance cho mỗi (cỡ, phân bố), seed + 1000, tức 12 instance.

### 5.2 Huấn luyện offline bằng PPO ([train.py](ppo/train.py))

Mỗi vòng huấn luyện gồm bốn bước:

1. **Thu thập** (`collect`): chọn ngẫu nhiên `batch_inst = 4` instance. Mỗi instance chạy `n_traj = 32` quỹ đạo on-policy (lấy mẫu). Mỗi quỹ đạo có λ riêng `(w, 1 − w)` với `w ~ U(0, 1)` và một phép D4 ngẫu nhiên.
2. **GAE** (`gae`) trên từng quỹ đạo, với `V(s_T) = 0`:
   ```
   δ_t = r_t + γ V(s_{t+1}) − V(s_t)
   A_t = δ_t + γ λ_GAE A_{t+1}          (γ = 1, λ_GAE = 0.95)
   R_t = A_t + V(s_t)
   ```
   Sau đó lợi thế được **chuẩn hóa trên toàn batch** (trừ trung bình, chia độ lệch chuẩn).
3. **Cập nhật PPO** (`ppo_update`): `epochs = 4` lượt. Mỗi lượt duyệt các instance theo thứ tự ngẫu nhiên, mỗi minibatch `mb = 512` bước của **cùng một instance**. Encoder được chạy lại có gradient, rồi tính:
   ```
   ρ     = exp(log π_θ(a|s) − log π_old(a|s))
   L_pol = −mean[ min(ρ A, clip(ρ, 1−ε, 1+ε) A) ]                 ε = 0.2
   L_V   = mean (V − R)²   (tùy chọn cắt V quanh V_old, vclip = 0 là tắt)
   H     = −Σ π log π      (entropy trên các hành động hợp lệ)
   L     = L_pol + 0.5 · L_V − c_H · H
   ```
   - `c_H` giảm tuyến tính từ `ent = 0.01` về 0 theo số vòng.
   - Cắt chuẩn gradient ở `grad_clip = 1.0`. Bộ tối ưu Adam, `lr = 1e-4`.
   - **Dừng sớm** các epoch khi KL xấp xỉ `mean(log π_old − log π)` vượt `target_kl = 0.03`.
4. **Đánh giá**: cứ `eval_every = 25` vòng, giải mã **tham lam** trên tập validation với 11 λ Das–Dennis (M = 10) × 8 phép D4, lọc không trội, rồi lấy **HV trung bình**. Checkpoint có HV validation tốt nhất được lưu thành `best.pt`; `last.pt` được lưu mỗi 25 vòng.

Mỗi vòng, `train_log.csv` ghi lại `it`, `ret` (tổng thưởng trung bình), `f1n`, `f2n`, tỉ lệ không khả thi, `ent`, `kl`, `clip`, `vloss`, `gnorm`, `val_hv` và `t`.

Bảng siêu tham số (`ppo.train` trong `rl/config.yaml`):

| Nhóm | Tham số |
|---|---|
| Dữ liệu | `sizes = [S10,S20,S30,L100]`, `count = 10`, `data_seed = 1000` |
| Thu thập | `iters = 300`, `batch_inst = 4`, `n_traj = 32` |
| PPO | `lr = 1e-4`, `epochs = 4`, `mb = 512`, `clip = 0.2`, `vclip = 0`, `vf_coef = 0.5`, `ent = 0.01 → 0`, `gamma = 1.0`, `gae_lambda = 0.95`, `target_kl = 0.03`, `grad_clip = 1.0` |
| Mạng | `d = 128`, `layers = 3`, `heads = 8`, `ffn = 512` |

### 5.3 Sử dụng chính sách trong NSGA-II 

`PPOCtx` thay `rl/core/operators.Ctx` với cùng giao diện `decode(specs, greedy)`, nên mạng PPO làm các toán tử của KL-NSGA-II-RL:

- **O1**: lấy mẫu tự do theo λ.
- **O2** (phá–xây) và **O3** (lai ghép lộ trình): dùng **teacher forcing** trong `Env`:
  - `route_guide`: đi theo lộ trình xe cho trước nếu mask cho phép;
  - `arc_guide`: giữ lại các sortie đã có trên từng cung;
  - `guide_free`: cung không được chỉ định thì để mạng chọn tự do hoặc bỏ trống;
  - `blocked`: nút thông tin giữ chỗ cho sortie được giữ.

  Bước được hướng dẫn áp dụng thẳng, không hỏi mạng; mạng chỉ điền phần bị phá.
- **O4/O5**: tìm kiếm cục bộ trên lời giải (`rl/core`).

Lời giải được dựng lại bằng `rl/core/utils.Sol`, và simulator của `moo` là trọng tài cuối cùng về tính khả thi và mục tiêu. Mọi điểm trên mặt Pareto được kiểm tra lại bằng `moo/utils.verify_solution`.

**Chế độ `offline`**: mạng cố định, chỉ dùng làm toán tử.

**Chế độ `online`** (thích nghi theo instance, kiểu EAS): **đóng băng** encoder và toàn bộ thân mạng, chỉ tinh chỉnh **adapter** bằng Adam (`adapt_lr = 1e-3`). Cứ `U = 10` thế hệ một lần:

1. **Học bắt chước elite**: lấy tối đa `max_elite = 64` lời giải trong archive, gán cho mỗi lời giải λ gần nhất (scalar hóa có trọng số). Sau đó **phát lại** chúng bằng `Env(imitate=True)`: bước có ≥ 2 hành động hợp lệ dừng lại, ghi quan sát và hành động của elite. Lời giải nào không tái tạo đúng chữ ký thì bị bỏ. Mất mát là `L_NLL = −mean log π(a_elite | s, λ)`. Vì elite đã qua đánh bóng và O5, mạng **chưng cất được cả phần cải thiện của tìm kiếm cục bộ**.
2. **PPO-clip trên mẫu mới**: `n_lam = 4` λ × `n_traj = 16` quỹ đạo. Lợi thế `A = R − mean(R cùng λ)` (baseline chung kiểu POMO, **không dùng critic**), chuẩn hóa theo độ lệch chuẩn.
3. Tổng mất mát `L = L_PPO + α · L_NLL` (`α = 0.5`), chạy `adapt_epochs = 4` lượt, minibatch `adapt_mb = 512`, `adapt_clip = 0.2`, cắt chuẩn gradient adapter ở 1.0.
4. Các mẫu mới ở bước 2 được **trả về làm con (O1)** cho NSGA-II, nên không lãng phí lượt giải mã nào.

Lệnh chạy (trong thư mục `rl`):
```
python ppo/train.py                                                   # huấn luyện
python ppo/solve.py --subfolder S/N10 --nsga2                         # giải, chế độ online
python ppo/solve.py --subfolder S/N10 --nsga2 --nsga2-mode offline    # giải, chế độ offline
```

---

## 6. Kết quả thực nghiệm

### 6.1 Thiết lập

- **Bộ test**: các instance chính thức với seed 42–46 × phân bố `C, R, RC`, tức **15 instance cho mỗi cỡ** `S/N10, S/N20, S/N30, L/N100` (60 instance tổng cộng), không trùng dữ liệu huấn luyện.
- **Chỉ số**: hypervolume (HV) tính lại từ mặt Pareto lưu trong file, cùng một cách cho mọi phương pháp: mục tiêu chuẩn hóa `o1 = 1 − f1/F1_REF`, `o2 = f2/F2_REF`, điểm tham chiếu (1, 1). HV càng lớn càng tốt.
- **NSGA-II trong `rl`**: `pop = 100`, `gen = 100`. Cả hai cấu hình PPO dưới đây chạy ở chế độ **offline** (mạng cố định, checkpoint `best.pt`).
- **Các phương pháp so sánh**:

| Ký hiệu | Mô tả |
|---|---|
| moo NSGA-II | NSGA-II của thư mục `moo` |
| moo PFG-MOEA | PFG-MOEA của thư mục `moo` |
| NSGA-II thuần | NSGA-II trong `rl`, không dùng mạng |
| POMO | NSGA-II + chính sách POMO huấn luyện trên cùng dữ liệu |
| PPO (O1–O4) | NSGA-II + chính sách PPO, toán tử O1–O4 |
| **PPO (O1–O5)** | NSGA-II + chính sách PPO, toán tử O1–O5 |

Số liệu lấy từ `rl/outputs/compare/vs_moo_nsga2.json`.

### 6.2 Quá trình huấn luyện

Ở lần chạy gần nhất, HV tham lam trên tập validation tăng từ **0,364** (vòng 25) lên **0,618** (vòng 200, được lưu làm `best.pt`), sau đó gần như bão hòa (0,615 ở vòng 225). Tỉ lệ lời giải không khả thi luôn bằng 0. KL giữa hai lần cập nhật nằm trong khoảng 0,01–0,06 và tỉ lệ bị cắt khoảng 8–14%, cho thấy cập nhật ổn định.

### 6.3 Hypervolume trung bình (15 instance mỗi cỡ)

| Cỡ | moo NSGA-II | moo PFG-MOEA | NSGA-II thuần | POMO | PPO (O1–O4) | **PPO (O1–O5)** |
|---|---|---|---|---|---|---|
| S/N10 | 0,8978 | 0,8977 | 0,8773 | 0,8881 | 0,9016 | **0,9028** |
| S/N20 | 0,8355 | 0,8357 | 0,7922 | 0,8126 | 0,8367 | **0,8384** |
| S/N30 | 0,7853 | 0,7863 | 0,7186 | 0,7437 | 0,7816 | **0,7871** |
| L/N100 | 0,3913 | 0,4007 | 0,2743 | 0,3441 | 0,3905 | **0,4080** |

### 6.4 Thời gian chạy trung bình và số điểm Pareto trung bình

| Cỡ | moo NSGA-II | moo PFG-MOEA | NSGA-II thuần | POMO | PPO (O1–O4) | PPO (O1–O5) |
|---|---|---|---|---|---|---|
| S/N10 | 5,5 s / 31 | 4,4 s / 31 | 24,7 s / 19 | 35,8 s / 20 | 30,6 s / 25 | 19,8 s / 27 |
| S/N20 | 12,5 s / 94 | 8,6 s / 94 | 27,0 s / 43 | 43,5 s / 43 | 37,4 s / 57 | 21,9 s / 66 |
| S/N30 | 22,6 s / 149 | 11,7 s / 166 | 27,7 s / 63 | 54,1 s / 62 | 44,9 s / 89 | 31,4 s / 101 |
| L/N100 | 46,5 s / 127 | 20,2 s / 165 | 30,1 s / 46 | 48,3 s / 66 | 53,5 s / 80 | 34,6 s / 128 |

### 6.5 Số instance thắng / thua theo HV (trên 15 instance mỗi cỡ)

| Cỡ | PPO (O1–O4) vs POMO | PPO (O1–O5) vs POMO | PPO (O1–O5) vs moo NSGA-II | PPO (O1–O5) vs moo PFG-MOEA |
|---|---|---|---|---|
| S/N10 | 15 / 0 | 15 / 0 | 14 / 1 | 14 / 1 |
| S/N20 | 15 / 0 | 15 / 0 | 14 / 1 | 13 / 2 |
| S/N30 | 15 / 0 | 15 / 0 | 11 / 4 | 9 / 6 |
| L/N100 | 15 / 0 | 15 / 0 | 12 / 3 | 9 / 6 |

Cả hai cấu hình PPO thắng NSGA-II thuần ở toàn bộ 60/60 instance. Không có lỗi kiểm tra lời giải (`verify_errors = 0`) ở mọi cấu hình.

### 6.6 Nhận xét

- **PPO vượt POMO rõ rệt**: thắng 60/60 instance ở cả hai cấu hình. Khoảng cách HV tăng theo kích thước (+0,015 ở S/N10, +0,064 ở L/N100 với O1–O5), và PPO tìm được nhiều điểm Pareto hơn.
- **Mạng học được giúp NSGA-II đáng kể**: so với NSGA-II thuần, HV ở L/N100 tăng từ 0,274 lên 0,408 (+49%).
- **PPO (O1–O5) có HV trung bình cao nhất ở mọi cỡ**, kể cả so với hai thuật toán của `moo`. Ưu thế rõ nhất ở cỡ nhỏ (S/N10, S/N20: thắng 13–14/15). Ở S/N30 và L/N100, HV trung bình vẫn cao hơn, nhưng chỉ thắng PFG-MOEA 9/15 instance, tức hai phương pháp khá sát nhau.
- **Thêm O5 vừa tốt hơn vừa nhanh hơn**: so với O1–O4, HV cao hơn ở mọi cỡ, thời gian giảm 30–40% và số điểm Pareto nhiều hơn.
- **Hạn chế**: các thuật toán của `moo` vẫn nhanh hơn nhiều ở cỡ nhỏ (4–12 s so với 20–31 s), và PFG-MOEA nhanh hơn ở L/N100 (20 s so với 35 s). Chế độ online (tinh chỉnh adapter) chưa có trong bộ so sánh này.
