# Mạng chính sách PPO cho TD-TOP

Tài liệu mô tả mạng PPO theo code hiện tại trong [rl/ppo](../rl/ppo): bài toán được đưa về dạng nào, mạng nhìn thấy gì, cấu tạo ra sao, được huấn luyện thế nào và được dùng trong NSGA-II ở đâu.

## 1. Tổng quan

TD-TOP đa mục tiêu cần một tập lời giải cân bằng giữa tổng giá trị thông tin thu được (f1, cực đại) và năng lượng UAV (f2, cực tiểu). Thay vì huấn luyện một mạng cho mỗi mức cân bằng, ở đây **một mạng duy nhất** nhận thêm vector sở thích λ = (w1, w2), với w1 + w2 = 1. Đổi λ thì mạng sinh lời giải ở vùng khác của mặt Pareto.

Mạng dựng lời giải từng bước. Ở mỗi bước, nó nhìn trạng thái hiện tại và chọn một nút để đi tới, hoặc chọn một hành động đặc biệt như đóng sortie.

```
 instance ──► Encoder (Transformer) ──► H: vector đặc trưng của từng nút      (chạy 1 lần / instance)
                                        │
 trạng thái, λ ──► Ngữ cảnh + Khóa ◄────┘                                     (chạy lại ở mỗi bước)
                        │
                     Glimpse ──┬──► Adapter(λ) ──► Con trỏ ──► π(a | s, λ)     Actor
                               └──► MLP ─────────────────────► V(s, λ)         Critic
                                                                  (chỉ dùng khi huấn luyện)
```

| File | Vai trò |
|---|---|
| [common.py](../rl/ppo/common.py) | Nạp instance, đặc trưng tĩnh, phép đối xứng D4, sinh dữ liệu train/val, tính HV |
| [env.py](../rl/ppo/env.py) | Môi trường: hai giai đoạn, mask, phần thưởng, quan sát, teacher forcing |
| [model.py](../rl/ppo/model.py) | Mạng `PPONet` và hàm giải mã song song `rollout` |
| [train.py](../rl/ppo/train.py) | Huấn luyện PPO và đánh giá trên tập validation |
| [repair.py](../rl/ppo/repair.py) | Thước đo `val_ENTRY`: tỉ lệ con O2/O3 vào được archive cố định (`--val-entry`) |
| [adapt.py](../rl/ppo/adapt.py) | Thích nghi trực tuyến khi giải (`--adapt-every`, mặc định tắt) |
| [solve.py](../rl/ppo/solve.py) | Giải bằng PPO độc lập, hoặc NSGA-II + PPO (`--nsga2`) |
| [nsga2.py](../rl/ppo/nsga2.py), [operators.py](../rl/ppo/operators.py), [sol.py](../rl/ppo/sol.py) | Khung NSGA-II, các toán tử O1–O5 và biểu diễn lời giải |

---

## 2. Mô hình hóa thành MDP

Một tập (episode) dựng một lời giải hoàn chỉnh qua hai giai đoạn: **lộ trình xe tải**, rồi **các sortie UAV** gắn vào từng cung của lộ trình đó.

### 2.1 Không gian hành động

Các nút được đánh số: `0` là kho xuất phát, `1..R` là nút đường (xe tải), `R+1..R+I` là nút thông tin (UAV), `end` là kho cuối. Tổng cộng `n` nút. Hai giai đoạn dùng chung **n + 2 hành động**:

| Hành động | Giai đoạn 1: lộ trình xe | Giai đoạn 2: sortie UAV |
|---|---|---|
| `j < n` | xe hiện tại đi tới nút đường `j` | thêm nút thông tin `j` vào sortie đang mở |
| `SPEC0 = n` | kết thúc xe hiện tại | **STOP**: đóng sortie đang mở |
| `SPEC1 = n + 1` | không dùng | **NEXT_ARC**: sang cung kế tiếp |

### 2.2 Giai đoạn 1: lộ trình xe tải

- Xe `k` đang ở nút `cur` với thời gian đã dùng `t`. Nút đường `j` hợp lệ nếu chưa được thăm và xe còn kịp về kho: `t + tt[cur, j] + tt[j, end] ≤ T`.
- `SPEC0` chuyển sang xe kế tiếp. Riêng xe cuối chỉ được kết thúc khi mọi nút đường đã được thăm.
- **Ngõ cụt**: nếu xe cuối không còn hành động hợp lệ, môi trường chèn các nút còn lại vào vị trí rẻ nhất. Lộ trình thu được có thể vượt T; khi đó lời giải không khả thi.

### 2.3 Giai đoạn 2: sortie UAV

Môi trường duyệt lần lượt từng cung (a, b) của các lộ trình. Trên mỗi cung, xe `k` được mở tối đa `R[k]` sortie, và tổng số sortie của xe không vượt `cap[k]`.

**Chèn rẻ nhất.** Khi mạng chọn nút `j`, môi trường tự đặt `j` vào vị trí làm năng lượng sortie tăng ít nhất. Mạng chỉ cần quyết định **tập nút** của sortie; thứ tự bay do môi trường lo. Nếu chèn `j` giữa hai nút liên tiếp p và q, với `S` là tập nút của sortie sau khi chèn:

```
F_j = F + ut[p, j] + ut[j, q] − ut[p, q] + sv[j]                        thời gian của sortie
E_j = (năng lượng bay + ee[p, j] + ee[j, q] − ee[p, q])                 bay
      + p_srv · Σ_{i∈S} sv[i]                                           phục vụ
      + p_hover · max(0, tG − F_j)                                      lơ lửng chờ xe
```

trong đó `tG` là thời gian xe đi qua cung. Đây là chế độ của checkpoint hiện tại (`insert = True`). Chế độ cũ, nối nút vào cuối sortie, vẫn còn qua cờ `--no-insert`.

**Mask.** Nút `j` hợp lệ khi thỏa cả ba điều kiện:

1. `j` với tới được và chưa được phục vụ;
2. `E_j ≤ θ` (dung lượng pin);
3. xe vẫn về kho trước T sau khi chờ UAV.

`STOP` chỉ hợp lệ khi sortie đang có nút; `NEXT_ARC` chỉ hợp lệ khi sortie đang rỗng. Tập kết thúc khi hết cung, hoặc không còn nút nào để phục vụ.

### 2.4 Bước tự động

Bước chỉ có **một** hành động hợp lệ được áp dụng ngay, không hỏi mạng và không ghi vào quỹ đạo. Phần thưởng của nó được cộng vào quyết định thật gần nhất trước đó. Nhờ vậy, quỹ đạo chỉ chứa những bước mạng thực sự phải chọn.

### 2.5 Phần thưởng

```
r = w1 · ΔProfit / F1_REF − w2 · ΔEnergy / F2_REF
```

| Sự kiện | Phần thưởng |
|---|---|
| thêm nút `j` vào sortie | `+ w1 · profit[j] / F1_REF` |
| đóng sortie (STOP) | `− w2 · E_sortie / F2_REF` |
| lộ trình xe không khả thi sau giai đoạn 1 | `−1`, rồi kết thúc |
| các bước khác | 0 |

`F1_REF` là tổng giá trị các nút với tới được. `F2_REF` là dung lượng pin nhân với số sortie tối đa có thể dùng. Với lời giải khả thi, tổng phần thưởng đúng bằng `w1 · f1/F1_REF − w2 · f2/F2_REF`, tức tổng có trọng số của hai mục tiêu.

Cách vô hướng hóa này về lý thuyết chỉ nhắm tới các điểm Pareto trên bao lồi. Điểm nằm ngoài bao lồi vẫn có thể xuất hiện nhờ lấy mẫu và nhờ các toán tử của NSGA-II.

---

## 3. Đầu vào của mạng

### 3.1 Đặc trưng tĩnh của nút (12 chiều)

| Chỉ số | Đặc trưng |
|---|---|
| 0–1 | tọa độ so với kho, chia cho khoảng cách trục lớn nhất, nằm trong [−1, 1] |
| 2–5 | loại nút (one-hot): kho xuất phát, nút đường, nút thông tin, kho cuối |
| 6 | giá trị / giá trị lớn nhất |
| 7 | thời gian phục vụ / T × 10 |
| 8 | năng lượng sortie chỉ phục vụ nút này / θ, cắt ở 2 (nút không với tới được nhận 2) |
| 9 | thời gian bay từ kho / T × 10 |
| 10 | thời gian xe tải từ kho / T |
| 11 | cờ: UAV với tới được |

**Đối xứng D4.** Xoay hoặc lật bản đồ quanh kho không làm thay đổi bài toán. Mỗi instance được mã hóa dưới 8 phép đối xứng, tạo tensor `[8, n, 12]`; chỉ hai cột tọa độ thay đổi. Mỗi lần giải mã dùng một trong 8 bản, vừa tăng dữ liệu khi huấn luyện, vừa tăng đa dạng khi giải.

### 3.2 Đặc trưng động của nút (9 chiều)

| Chỉ số | Giai đoạn 1 | Giai đoạn 2 |
|---|---|---|
| 0 | chưa thăm | còn phục vụ được |
| 1 | thời gian xe từ nút hiện tại / T | thời gian bay từ nút hiện tại / T × 10 |
| 2 | (thời gian nếu đi qua nút rồi về kho) / T | `E_j / θ`, cắt trong [0, 2] |
| 3 | 0 | thời gian xe bị kéo dài / thời gian còn dư, cắt trong [0, 2] |
| 4 | hợp lệ (mask) | hợp lệ (mask) |
| 5 | không còn chờ thăm (kể cả nút không phải nút đường) | nút thông tin không còn phục vụ được |
| **6** | 0 | lợi ích biên `g_j = c · profit[j] / F1_REF` |
| **7** | 0 | chi phí biên `k_j = c · (E_j − E_hiện tại) / F2_REF`, cắt trong [0, 10] |
| **8** | 0 | `w1 · g_j − w2 · k_j`, cắt trong [−10, 10] |

Ba đặc trưng 6–8 (bộ **v2**) cho mạng thấy lợi ích và chi phí của từng nút theo đúng thang của phần thưởng; `c` là số nút với tới được, để giá trị ở cỡ 1. Chúng bằng 0 với nút không hợp lệ.

Ở giai đoạn 2, "nút hiện tại" là nút vừa được chọn vào sortie, hoặc đầu cung `a` nếu sortie còn rỗng.

### 3.3 Đặc trưng toàn cục (13 chiều)

| Chỉ số | Ý nghĩa |
|---|---|
| 0 | giai đoạn (0 hoặc 1) |
| 1 | chỉ số xe / số xe |
| 2 | thời gian đã dùng của xe / T |
| 3 | tiến độ duyệt cung |
| 4 | số sortie đã mở trên cung / R[k] |
| 5 | số sortie của xe / cap[k] |
| 6 | số nút trong sortie đang mở / 5 |
| 7 | năng lượng sortie đang mở / θ |
| 8 | tổng giá trị còn khai thác được / F1_REF |
| 9 | tỉ lệ nút đường chưa thăm |
| **10–11** | **λ = (w1, w2)** |
| **12** | chi phí của sortie đang mở theo thang phần thưởng: `c · E_hiện tại / F2_REF`, cắt ở 10 |

Chỉ số 3–8 và 12 bằng 0 ở giai đoạn 1; chỉ số 9 bằng 0 ở giai đoạn 2.

---

## 4. Kiến trúc mạng

Mạng có d = 128, tổng cộng **913 665 tham số**:

| Khối | Cấu tạo | Tham số |
|---|---|---|
| Encoder | Linear(12→d), 3 lớp Transformer (8 head, FFN 512), LayerNorm | 596 736 |
| Khóa | Linear(9→d), 2 vector đặc biệt, embedding giai đoạn (dùng chung với ngữ cảnh) | 1 792 |
| Ngữ cảnh | MLP toàn cục (13→d→d), MLP ghép (5d→d→d) | 116 864 |
| Glimpse | attention 8 head | 66 048 |
| Adapter | FiLM theo λ và MLP residual | 66 432 |
| Con trỏ | W_q, W_k, không bias | 32 768 |
| Critic | MLP (2d→d→1) | 33 025 |

Luồng tính toán cho một batch `B` trạng thái:

```
H    = LayerNorm(Transformer(Linear(static)))                      [8, n, d]     1 lần / instance
Ha   = H[phép D4 của từng trạng thái]                              [B, n, d]
e    = Embedding(giai đoạn)                                        [B, d]
keys = [ Ha + Linear(dyn) ;  spec + e ]                            [B, n+2, d]
c    = MLP([ mean(Ha), Ha[cur], Ha[a], Ha[b], MLP(glob) + e ])     [B, d]
g    = MultiHeadAttention(query = c, key = value = keys, mask)     [B, d]
V    = MLP([c, g])                                                 [B]
g'   = Adapter(g, λ)                                               [B, d]
u_j  = C · tanh( (W_q g')ᵀ (W_k keys_j) / √d ),   C = 10           [B, n+2]
π    = softmax(u), hành động không hợp lệ bị gán −10⁹              [B, n+2]
```

### 4.1 Encoder

Encoder là Transformer pre-norm, không dropout. Mỗi nút chú ý tới mọi nút khác, nên vector của nó chứa cả thông tin về vị trí tương đối trong toàn bản đồ. Encoder không dùng mã hóa vị trí, vì các nút là một tập không có thứ tự; nhờ đó mạng nhận được instance có số nút bất kỳ.

Encoder chiếm khoảng 65% tham số nhưng chỉ phụ thuộc dữ liệu tĩnh. Khi giải, nó chạy **một lần cho mỗi instance**; mỗi bước giải mã chỉ chạy phần còn lại của mạng.

### 4.2 Khóa

Mỗi hành động có một vector khóa:

- **Nút**: vector tĩnh từ encoder cộng với phép chiếu của 9 đặc trưng động. Trạng thái mới được phản ánh mà không cần chạy lại encoder.
- **`SPEC0` và `SPEC1`**: hai vector học được, cộng với embedding giai đoạn. Vì vậy `SPEC0` mang nghĩa "kết thúc xe" ở giai đoạn 1 và "đóng sortie" ở giai đoạn 2.

### 4.3 Ngữ cảnh

Ngữ cảnh `c` tóm tắt tình huống hiện tại, ghép từ năm vector:

1. trung bình mọi nút (toàn bản đồ);
2. nút hiện tại;
3. nút `a` và
4. nút `b`: hai đầu cung ở giai đoạn 2; vị trí xe và kho cuối ở giai đoạn 1;
5. đặc trưng toàn cục (gồm cả λ) cộng với embedding giai đoạn.

### 4.4 Actor: glimpse và con trỏ

Actor chọn hành động qua hai bước.

1. **Glimpse**: ngữ cảnh `c` chú ý tới khóa của các hành động hợp lệ, cho ra vector `g`. Nhờ vậy, trước khi chọn, mạng biết hiện có những lựa chọn nào.
2. **Con trỏ**: sau khi qua adapter, `g'` được so khớp với từng khóa để cho điểm `u_j`. Hàm tanh và hệ số C = 10 giữ điểm trong [−10, 10], tránh chính sách trở nên quá tất định.

Xác suất được chuẩn hóa trên các hành động hợp lệ, nên mạng không bao giờ chọn hành động vi phạm mask.

### 4.5 Adapter theo λ

λ đi vào mạng ở hai chỗ: ngữ cảnh và adapter. Adapter nằm ngay trước con trỏ, giúp λ tác động trực tiếp lên quyết định:

```
z     = ReLU(Linear(λ))
γ, β  = Linear(z)
g'    = g + W2 · ReLU( (W1 g) · (1 + γ) + β )
```

Đây là điều biến FiLM: λ quyết định hệ số co giãn γ và độ dịch β của từng chiều ẩn. `W2` khởi tạo bằng 0, nên lúc đầu `g' = g` và adapter chỉ dần có tác dụng trong quá trình huấn luyện. Trong checkpoint hiện tại, `W2` đã khác 0.

### 4.6 Critic

Critic ước lượng V(s, λ) từ `[c, g]`, lấy `g` **trước** adapter. Nó dùng chung encoder, ngữ cảnh và glimpse với actor, và **chỉ dùng khi huấn luyện**: kết quả giải không phụ thuộc vào đầu ra của critic.

**`vf_detach`.** Với `baseline = group` (cấu hình hiện tại), critic không tham gia tính lợi thế (mục 5.2). Khi đó `[c, g]` được cắt gradient trước khi vào critic, để mất mát giá trị không kéo thân mạng chung theo hướng khác với actor. Tùy chọn này tự bật khi `baseline = group` và tự tắt khi `baseline = gae`; có thể đổi bằng `--vf-detach` / `--no-vf-detach`. Nó chỉ ảnh hưởng tới huấn luyện. Tác dụng của nó chưa được đo bằng thí nghiệm có kiểm soát.

### 4.7 Giải mã song song

Nhiều lời giải của cùng một instance được dựng đồng thời và dùng chung `H`. Ở mỗi vòng, các trạng thái chưa xong được gom thành khối (tối đa 512 khi huấn luyện, 1024 khi giải) rồi đưa qua mạng một lần. Hành động được chọn theo một trong hai cách:

- **tham lam**: lấy hành động có xác suất lớn nhất;
- **lấy mẫu**: chọn ngẫu nhiên theo π, cho kết quả đa dạng hơn.

---

## 5. Huấn luyện và sử dụng

### 5.1 Dữ liệu

| Tập | Instance | Seed |
|---|---|---|
| Huấn luyện | 6 cỡ (S10, S20, S30, L100, L200, L300) × 3 phân bố × 10 = **180** | từ 1000 |
| Validation | 6 cỡ × 3 phân bố × 3 = **54** | từ 2000 |
| Test | 5 cỡ × 3 phân bố × 5 = **75** | 42–46 |

Cả ba tập được sinh bởi cùng bộ sinh `data/data.py` và không trùng seed.

### 5.2 Thuật toán PPO

Mỗi vòng trong 800 vòng gồm bốn bước.

**Bước 1. Thu thập.** Chọn ngẫu nhiên 4 instance. Trên mỗi instance, lấy 8 giá trị w1 ~ U(0, 1). Mỗi λ chạy 4 quỹ đạo lấy mẫu, mỗi quỹ đạo dùng một phép D4 khác nhau. Tổng cộng 32 quỹ đạo mỗi instance.

**Episode phá–xây.** Với mỗi instance trong vòng, xác suất 0,5 (`p_repair`) episode không dựng lời giải từ đầu mà tập đúng việc mạng phải làm ở O2/O3: mạng lấy mẫu cha, O4 cải thiện cha tối đa 20 bước rồi đánh bóng, sau đó phá kiểu O2 (70%, ρ ~ U(0,2; 0,4)) hoặc lai kiểu O3 (30%). Phần giữ lại của cha được áp dụng bằng teacher forcing, mạng chỉ dựng phần bị phá. Bốn quỹ đạo của một nhóm dùng chung cha, phần phá và λ, nên lợi thế chỉ đo chất lượng phần mạng dựng.

**Bước 2. Tính lợi thế.** Bốn quỹ đạo cùng λ tạo thành một nhóm và làm mốc so sánh cho nhau, theo ý tưởng của POMO:

```
A(τ) = R(τ) − trung bình R của nhóm cùng λ
```

Mọi bước trong quỹ đạo τ nhận cùng lợi thế này. So sánh trong cùng instance và cùng λ loại bỏ được phần chênh lệch chỉ do bài toán dễ hay khó. Sau đó lợi thế được chuẩn hóa về trung bình 0, độ lệch chuẩn 1 **trong từng instance**, để instance có phần thưởng lớn (phân bố C) không lấn át instance có phần thưởng nhỏ (phân bố R).

Mục tiêu của critic được tính riêng bằng GAE (γ = 1, λ_GAE = 0,95). Nếu chọn `--baseline gae` thì lợi thế cũng lấy từ GAE.

**Bước 3. Cập nhật.** Tối đa 4 lượt qua dữ liệu. Mỗi minibatch gồm tối đa 512 bước của cùng một instance, và encoder được chạy lại có gradient ở mỗi minibatch.

```
ρ     = π_θ(a|s, λ) / π_old(a|s, λ)
L_pol = −mean[ min(ρ·A, clip(ρ, 0,8, 1,2)·A) ]
L_V   = mean[ (V − mục tiêu)² ]
L     = L_pol + 0,5·L_V − c_H · entropy
```

Phép cắt ρ giữ cho chính sách mới không lệch quá xa chính sách đã thu thập dữ liệu. Entropy khuyến khích khám phá; hệ số c_H giảm tuyến tính từ 0,01 về 0,003. Nếu KL xấp xỉ sau một lượt vượt 0,03 thì bỏ các lượt còn lại.

**Bước 4. Đánh giá.** Cứ 25 vòng, giải mã tham lam tập validation với 11 giá trị λ × 8 phép D4 rồi tính hai chỉ số:

- **HV**: hypervolume trung bình. Mạng có HV cao nhất được lưu thành `best.pt`.
- **UT** (expected utility): `mean_λ max_r λᵀr`, với `r = (f1/F1_REF, −f2/F2_REF)`. HV có thể cao chỉ nhờ đa dạng D4, nên UT cho thêm góc nhìn về chất lượng theo từng sở thích.

**Bảng siêu tham số** (mục `ppo.train` trong [config.yaml](../rl/config.yaml)):

| Nhóm | Giá trị |
|---|---|
| Thu thập | `iters = 800`, `batch_inst = 4`, `n_traj = 32`, `baseline = group`, `group = 4` |
| Tối ưu | Adam, `lr = 1e-4` giảm cosine về `1e-5`, `epochs = 4`, `mb = 512`, `grad_clip = 1` |
| PPO | `clip = 0.2`, `vf_coef = 0.5`, `vclip = 0` (tắt), `target_kl = 0.03`, `ent = 0.01 → 0.003` |
| Critic | `gamma = 1`, `gae_lambda = 0.95`, `vf_detach` tự động |
| Episode phá–xây | `p_repair = 0.5`, `repair_o3 = 0.3`, `repair_rho = [0.2, 0.4]`, `repair_ls = 20` |
| Mạng | `d = 128`, `layers = 3`, `heads = 8`, `ffn = 512`, `feat = v2` |

**Checkpoint** (trong `rl/outputs/ppo/checkpoints/`, mạng R2, huấn luyện từ đầu 800 vòng, 4,45 giờ trên GPU):

| File | Chọn theo | Vòng | val_HV |
|---|---|---|---|
| **`best_rep.pt`** (mạng chính, mặc định của mọi script) | val_REP: ΔHV khi thêm con của O2 vào 6 cha | 750 | 0,7548 |
| `best.pt` | val_HV | 550 | 0,7590 |
| `last.pt` | vòng cuối | 800 | 0,7532 |

`best_rep.pt` được chọn làm mạng chính vì cho kết quả tốt nhất khi chạy trong PPOPS ([tang_dong_gop_ppo.md](tang_dong_gop_ppo.md)), không phải vì val_REP: val_REP không phản ánh đúng tác dụng trong PPOPS, lần huấn luyện sau nên dùng `--val-entry`. File checkpoint có lưu tham số huấn luyện (`train_args`).

**Tùy chọn huấn luyện**, mặc định tắt và không có trong cấu hình trên:

| Cờ | Tác dụng |
|---|---|
| `--mb-mode lambda` | mỗi minibatch chỉ chứa một λ |
| `--cor-beta` | COR: khi gradient của hai λ xung đột, phạt thay đổi chính sách ở λ còn lại; cần `--mb-mode lambda` |
| `--oadm-coef` | OADM: học thêm cách dự đoán biểu diễn của trạng thái kế tiếp khi λ bị che |

### 5.3 Sử dụng trong NSGA-II

Khi giải, mạng được **giữ cố định** và đóng vai trò toán tử sinh lời giải.

| Thành phần | Dùng mạng? | Cách hoạt động |
|---|---|---|
| Khởi tạo | có | khoảng 100 lời giải với λ trải đều, nửa tham lam và nửa lấy mẫu; bổ sung thêm 100 lời giải heuristic |
| **O1** lấy mẫu | có | nửa số λ lấy ngẫu nhiên, nửa nhắm vào vùng thưa của mặt Pareto |
| **O2** phá–xây | có | xóa sortie trên 20–40% số cung, mạng xây lại phần đã xóa; xác suất 0,3 đổi lộ trình xe trước khi phá |
| **O3** lai lộ trình | có | lai OX hai lộ trình xe, giữ sortie trên các cung còn tồn tại, mạng điền phần còn lại |
| **O4** tìm kiếm cục bộ | không | leo đồi bằng các phép đổi trên sortie và lộ trình |
| **O5** thang Pareto | không | chèn dần và xóa dần nút từ một lời giải cha để lấp khoảng trống |

**Teacher forcing ở O2 và O3.** Phần được giữ lại của cha được áp dụng thẳng, mạng không can thiệp. Các nút thuộc phần giữ lại bị khóa, nên mạng chỉ quyết định phần bị phá.

**Chọn λ.** Trước mỗi thế hệ, mỗi lời giải được gán λ mà tại đó nó cạnh tranh tốt nhất so với archive. O2 dùng λ của cha, O3 dùng trung bình λ của hai cha.

**Đánh bóng.** Mỗi lời giải do O1–O3 sinh ra có xác suất 0,5 được tối ưu lại thứ tự bay và vị trí cung của sortie, giữ nguyên tập nút phục vụ.

Bộ mô phỏng của `moo` tính lại mục tiêu và tính khả thi của mọi lời giải. Mặt Pareto cuối cùng được kiểm tra thêm một lần bằng `moo/utils.verify_solution`.

Lệnh chạy, trong thư mục `rl`:

```bash
python ppo/train.py --out outputs/ppo/<tên>              # huấn luyện; mặc định lưu vào outputs/ppo/new
python ppo/solve.py --subfolder S/N10                    # PPO độc lập
python ppo/solve.py --subfolder S/N10 --nsga2            # NSGA-II + PPO, O1–O5
```

Mã giả của PPOPS: [readrl.md](readrl.md) mục 5.4.

### 5.4 Chi tiết cài đặt

Theo [model.py](../rl/ppo/model.py):

- Các MLP và FFN của Transformer dùng ReLU.
- Trong adapter, `z` có 128 chiều; mọi phép chiếu (gồm `W1`, `W2`) đều có bias.
- Glimpse là `nn.MultiheadAttention` chuẩn của PyTorch, 8 head.
