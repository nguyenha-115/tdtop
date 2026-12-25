# PPOPS: NSGA-II kết hợp mạng chính sách PPO cho TD-TOP


PPOPS có hai phần:

1. **Mạng chính sách PPO** π_θ(a | s, λ): *một* mạng, nhận thêm vector sở thích λ = (w1, w2), w1 + w2 = 1, dựng lời giải từng bước. Đổi λ thì mạng sinh lời giải ở vùng khác của mặt Pareto. Mạng được huấn luyện offline bằng PPO.
2. **Khung tiến hóa NSGA-II** dùng mạng đã đóng băng làm toán tử sinh lời giải (O1–O3), cộng hai toán tử không dùng mạng (O4, O5) và các cơ chế phụ trợ (archive, chọn toán tử thích nghi, chọn cha theo lưới PFG).

```
  huấn luyện (offline, 1 lần)                       giải một instance (online)
  ───────────────────────────                       ───────────────────────────────────────────
  180 instance × λ ~ U  ──PPO──►  mạng π_θ  ──────► khởi tạo ► [ O1 O2 O3 | O4 O5 ] ► chọn lọc NSGA-II
                                  (đóng băng)                    ▲ mạng             ▲ không mạng │
                                                                 └──────────  archive Pareto ◄────┘
```

---

## 1. Mô hình hóa thành MDP

Một tập (episode) dựng một lời giải hoàn chỉnh qua hai giai đoạn: **lộ trình xe tải**, rồi **các sortie UAV** gắn vào từng cung của lộ trình đó.

### 1.1 Không gian hành động

Các nút được đánh số: `0` là kho xuất phát, `1..R` là nút đường (xe tải), `R+1..R+I` là nút thông tin (UAV), `end` là kho cuối. Tổng cộng `n` nút. Hai giai đoạn dùng chung **n + 2 hành động**:

| Hành động | Giai đoạn 1: lộ trình xe | Giai đoạn 2: sortie UAV |
|---|---|---|
| `j < n` | xe hiện tại đi tới nút đường `j` | thêm nút thông tin `j` vào sortie đang mở |
| `SPEC0 = n` | kết thúc xe hiện tại | **STOP**: đóng sortie đang mở |
| `SPEC1 = n + 1` | không dùng | **NEXT_ARC**: sang cung kế tiếp |

### 1.2 Giai đoạn 1: lộ trình xe tải

- Xe `k` đang ở nút `cur` với thời gian đã dùng `t`. Nút đường `j` hợp lệ nếu chưa được thăm và xe còn kịp về kho: `t + tt[cur, j] + tt[j, end] ≤ T`.
- `SPEC0` chuyển sang xe kế tiếp. Riêng xe cuối chỉ được kết thúc khi mọi nút đường đã được thăm.
- **Ngõ cụt**: nếu xe cuối không còn hành động hợp lệ, môi trường chèn các nút còn lại vào vị trí rẻ nhất. Lộ trình thu được có thể vượt T; khi đó lời giải không khả thi.

### 1.3 Giai đoạn 2: sortie UAV

Môi trường duyệt lần lượt từng cung (a, b) của các lộ trình. Trên mỗi cung, xe `k` được mở tối đa `R[k]` sortie, và tổng số sortie của xe không vượt `cap[k]`.

**Chèn rẻ nhất.** Khi mạng chọn nút `j`, môi trường tự đặt `j` vào vị trí làm năng lượng sortie tăng ít nhất. Mạng chỉ quyết định **tập nút** của sortie; thứ tự bay do môi trường lo. Nếu chèn `j` giữa hai nút liên tiếp p và q, với `S` là tập nút của sortie sau khi chèn:

```
F_j = F + ut[p, j] + ut[j, q] − ut[p, q] + sv[j]                        thời gian của sortie
E_j = (năng lượng bay + ee[p, j] + ee[j, q] − ee[p, q])                 bay
      + p_srv · Σ_{i∈S} sv[i]                                           phục vụ
      + p_hover · max(0, tG − F_j)                                      lơ lửng chờ xe
```

trong đó `tG` là thời gian xe đi qua cung. Đây là chế độ của checkpoint hiện tại (`insert = True`); chế độ cũ, nối nút vào cuối sortie, còn qua cờ `--no-insert`.

**Mask.** Nút `j` hợp lệ khi thỏa cả ba điều kiện: (1) `j` với tới được và chưa được phục vụ; (2) `E_j ≤ θ` (dung lượng pin); (3) xe vẫn về kho trước T sau khi chờ UAV. `STOP` chỉ hợp lệ khi sortie đang có nút; `NEXT_ARC` chỉ hợp lệ khi sortie đang rỗng. Tập kết thúc khi hết cung, hoặc không còn nút nào để phục vụ.

### 1.4 Bước tự động

Bước chỉ có **một** hành động hợp lệ được áp dụng ngay, không hỏi mạng và không ghi vào quỹ đạo. Phần thưởng của nó được cộng vào quyết định thật gần nhất trước đó. Quỹ đạo chỉ chứa những bước mạng thực sự phải chọn.

### 1.5 Phần thưởng

```
r = w1 · ΔProfit / F1_REF − w2 · ΔEnergy / F2_REF
```

| Sự kiện | Phần thưởng |
|---|---|
| thêm nút `j` vào sortie | `+ w1 · profit[j] / F1_REF` |
| đóng sortie (STOP) | `− w2 · E_sortie / F2_REF` |
| lộ trình xe không khả thi sau giai đoạn 1 | `−1`, rồi kết thúc |
| các bước khác | 0 |

`F1_REF` là tổng giá trị các nút với tới được; `F2_REF` là dung lượng pin nhân với số sortie tối đa có thể dùng. Với lời giải khả thi, tổng phần thưởng đúng bằng `w1 · f1/F1_REF − w2 · f2/F2_REF`.

Vô hướng hóa tổng có trọng số về lý thuyết chỉ nhắm tới các điểm Pareto trên bao lồi. Điểm ngoài bao lồi vẫn có thể xuất hiện nhờ lấy mẫu và nhờ các toán tử tiến hóa (mục 4).

---

## 2. Đầu vào của mạng

### 2.1 Đặc trưng tĩnh của nút (12 chiều)

| Chỉ số | Đặc trưng |
|---|---|
| 0–1 | tọa độ so với kho, chia cho khoảng cách trục lớn nhất, trong [−1, 1] |
| 2–5 | loại nút (one-hot): kho xuất phát, nút đường, nút thông tin, kho cuối |
| 6 | giá trị / giá trị lớn nhất |
| 7 | thời gian phục vụ / T × 10 |
| 8 | năng lượng sortie chỉ phục vụ nút này / θ, cắt ở 2 (nút không với tới được nhận 2) |
| 9 | thời gian bay từ kho / T × 10 |
| 10 | thời gian xe tải từ kho / T |
| 11 | cờ: UAV với tới được |

**Đối xứng D4.** Xoay hoặc lật bản đồ quanh kho không làm đổi bài toán. Mỗi instance được mã hóa dưới 8 phép đối xứng, tạo tensor `[8, n, 12]` (chỉ hai cột tọa độ thay đổi). Mỗi lần giải mã dùng một trong 8 bản: tăng dữ liệu khi huấn luyện, tăng đa dạng khi giải.

### 2.2 Đặc trưng động của nút (9 chiều)

| Chỉ số | Giai đoạn 1 | Giai đoạn 2 |
|---|---|---|
| 0 | chưa thăm | còn phục vụ được |
| 1 | thời gian xe từ nút hiện tại / T | thời gian bay từ nút hiện tại / T × 10 |
| 2 | (thời gian nếu đi qua nút rồi về kho) / T | `E_j / θ`, cắt trong [0, 2] |
| 3 | 0 | thời gian xe bị kéo dài / thời gian còn dư, cắt trong [0, 2] |
| 4 | hợp lệ (mask) | hợp lệ (mask) |
| 5 | không còn chờ thăm | nút thông tin không còn phục vụ được |
| **6** | 0 | lợi ích biên `g_j = c · profit[j] / F1_REF` |
| **7** | 0 | chi phí biên `k_j = c · (E_j − E_hiện tại) / F2_REF`, cắt trong [0, 10] |
| **8** | 0 | `w1 · g_j − w2 · k_j`, cắt trong [−10, 10] |

Ba đặc trưng 6–8 (bộ **v2**) cho mạng thấy lợi ích và chi phí của từng nút theo đúng thang của phần thưởng; `c` là số nút với tới được, để giá trị ở cỡ 1. Chúng bằng 0 với nút không hợp lệ.

Ở giai đoạn 2, "nút hiện tại" là nút vừa được chọn vào sortie, hoặc đầu cung `a` nếu sortie còn rỗng.

### 2.3 Đặc trưng toàn cục (13 chiều)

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

## 3. Kiến trúc mạng

d = 128, tổng cộng **913 665 tham số**:

| Khối | Cấu tạo | Tham số |
|---|---|---|
| Encoder | Linear(12→d), 3 lớp Transformer (8 head, FFN 512), LayerNorm | 596 736 |
| Khóa | Linear(9→d), 2 vector đặc biệt, embedding giai đoạn (dùng chung với ngữ cảnh) | 1 792 |
| Ngữ cảnh | MLP toàn cục (13→d→d), MLP ghép (5d→d→d) | 116 864 |
| Glimpse | attention 8 head | 66 048 |
| Adapter | FiLM theo λ và MLP residual | 66 432 |
| Con trỏ | W_q, W_k, không bias | 32 768 |
| Critic | MLP (2d→d→1) | 33 025 |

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

- **Encoder**: Transformer pre-norm, không dropout, không mã hóa vị trí (các nút là một tập không thứ tự), nên nhận instance có số nút bất kỳ. Encoder chiếm ~65% tham số nhưng chỉ phụ thuộc dữ liệu tĩnh, nên khi giải chỉ chạy **một lần cho mỗi instance**; mỗi bước chỉ chạy phần còn lại.
- **Khóa**: mỗi hành động có một vector khóa. Nút = vector tĩnh từ encoder + phép chiếu của 9 đặc trưng động, nên trạng thái mới được phản ánh mà không chạy lại encoder. `SPEC0`, `SPEC1` là hai vector học được cộng embedding giai đoạn; vì vậy `SPEC0` mang nghĩa "kết thúc xe" ở giai đoạn 1 và "đóng sortie" ở giai đoạn 2.
- **Ngữ cảnh** `c`: ghép năm vector: trung bình mọi nút; nút hiện tại; nút `a` và `b` (hai đầu cung ở giai đoạn 2; vị trí xe và kho cuối ở giai đoạn 1); đặc trưng toàn cục (gồm λ) cộng embedding giai đoạn.
- **Actor**: glimpse cho `c` chú ý tới khóa của các hành động hợp lệ, ra `g`; sau adapter, `g'` được so khớp với từng khóa bằng con trỏ. Hàm tanh và C = 10 giữ điểm trong [−10, 10], tránh chính sách quá tất định. Xác suất chuẩn hóa trên hành động hợp lệ, nên mạng không bao giờ vi phạm mask.
- **Adapter theo λ** (FiLM): λ vào mạng ở hai chỗ, ngữ cảnh và adapter ngay trước con trỏ.

  ```
  z     = ReLU(Linear(λ))
  γ, β  = Linear(z)
  g'    = g + W2 · ReLU( (W1 g) · (1 + γ) + β )
  ```
  `W2` khởi tạo bằng 0 nên đầu huấn luyện `g' = g`; adapter chỉ dần có tác dụng.
- **Critic**: V(s, λ) từ `[c, g]` (lấy `g` *trước* adapter), dùng chung encoder, ngữ cảnh, glimpse với actor; **chỉ dùng khi huấn luyện**. Với `baseline = group` critic không tham gia tính lợi thế, nên `[c, g]` được cắt gradient (`vf_detach`) để mất mát giá trị không kéo thân mạng đi hướng khác actor. Tác dụng của `vf_detach` chưa được đo bằng thí nghiệm có kiểm soát.
- **Giải mã song song**: nhiều lời giải của cùng instance dựng đồng thời, dùng chung `H`. Mỗi vòng gom các trạng thái chưa xong thành khối (≤ 512 khi huấn luyện, ≤ 1024 khi giải) rồi qua mạng một lần. Hành động chọn **tham lam** (xác suất lớn nhất) hoặc **lấy mẫu** theo π.

---

## 4. Huấn luyện PPO

### 4.1 Dữ liệu

| Tập | Instance | Seed |
|---|---|---|
| Huấn luyện | 6 cỡ (S10, S20, S30, L100, L200, L300) × 3 phân bố (C, R, RC) × 10 = **180** | từ 1000 |
| Validation | 6 cỡ × 3 phân bố × 3 = **54** | từ 2000 |
| Test | 5 cỡ (S10, S20, S30, L100, L200) × 3 phân bố × 5 = **75** | 42–46 |

Ba tập sinh bởi cùng bộ sinh `data/data.py`, không trùng seed.

### 4.2 Thuật toán

Mỗi vòng trong 800 vòng gồm bốn bước.

**Bước 1. Thu thập.** Chọn ngẫu nhiên 4 instance. Mỗi instance lấy 8 giá trị w1 ~ U(0, 1); mỗi λ chạy 4 quỹ đạo lấy mẫu, mỗi quỹ đạo một phép D4 khác nhau: 32 quỹ đạo / instance.

**Episode phá–xây.** Với mỗi instance trong vòng, xác suất 0,5 (`p_repair`) episode không dựng lời giải từ đầu mà tập đúng việc mạng phải làm ở O2/O3: mạng lấy mẫu cha, O4 cải thiện cha tối đa 20 bước rồi đánh bóng, sau đó phá kiểu O2 (70%, ρ ~ U(0,2; 0,4)) hoặc lai kiểu O3 (30%). Phần giữ lại của cha được áp dụng bằng teacher forcing, mạng chỉ dựng phần bị phá. Bốn quỹ đạo của một nhóm dùng chung cha, phần phá và λ, nên lợi thế chỉ đo chất lượng phần mạng dựng.

**Bước 2. Lợi thế (kiểu POMO).** Bốn quỹ đạo cùng λ tạo thành một nhóm làm mốc cho nhau:

```
A(τ) = R(τ) − trung bình R của nhóm cùng λ
```

Mọi bước trong τ nhận cùng lợi thế. So trong cùng instance và cùng λ loại bỏ phần chênh lệch chỉ do bài toán dễ hay khó. Sau đó lợi thế được chuẩn hóa (trung bình 0, độ lệch chuẩn 1) **trong từng instance**, để instance có phần thưởng lớn (phân bố C) không lấn át instance có phần thưởng nhỏ (R). Mục tiêu của critic tính riêng bằng GAE (γ = 1, λ_GAE = 0,95); `--baseline gae` thì lợi thế cũng lấy từ GAE.

**Bước 3. Cập nhật.** Tối đa 4 lượt qua dữ liệu, mỗi minibatch ≤ 512 bước của cùng một instance, encoder chạy lại có gradient ở mỗi minibatch.

```
ρ     = π_θ(a|s, λ) / π_old(a|s, λ)
L_pol = −mean[ min(ρ·A, clip(ρ, 0,8, 1,2)·A) ]
L_V   = mean[ (V − mục tiêu)² ]
L     = L_pol + 0,5·L_V − c_H · entropy
```

c_H giảm tuyến tính từ 0,01 về 0,003. Nếu KL xấp xỉ sau một lượt vượt 0,03 thì bỏ các lượt còn lại.

**Bước 4. Đánh giá.** Cứ 25 vòng, giải mã tham lam tập validation với 11 giá trị λ × 8 phép D4, tính **HV** trung bình (mạng HV cao nhất lưu thành `best.pt`) và **UT** = `mean_λ max_r λᵀr`, `r = (f1/F1_REF, −f2/F2_REF)`. UT bổ sung cho HV, vì HV có thể cao chỉ nhờ đa dạng D4.

**Siêu tham số** (mục `ppo.train` trong [config.yaml](../rl/config.yaml)):

| Nhóm | Giá trị |
|---|---|
| Thu thập | `iters = 800`, `batch_inst = 4`, `n_traj = 32`, `baseline = group`, `group = 4` |
| Tối ưu | Adam, `lr = 1e-4` giảm cosine về `1e-5`, `epochs = 4`, `mb = 512`, `grad_clip = 1` |
| PPO | `clip = 0.2`, `vf_coef = 0.5`, `vclip = 0`, `target_kl = 0.03`, `ent = 0.01 → 0.003` |
| Critic | `gamma = 1`, `gae_lambda = 0.95`, `vf_detach` tự động |
| Episode phá–xây | `p_repair = 0.5`, `repair_o3 = 0.3`, `repair_rho = [0.2, 0.4]`, `repair_ls = 20` |
| Mạng | `d = 128`, `layers = 3`, `heads = 8`, `ffn = 512`, `feat = v2` |

**Checkpoint** (trong `rl/outputs/ppo/checkpoints/`, mạng R2, huấn luyện từ đầu 800 vòng, 4,45 giờ trên GPU):

| File | Chọn theo | Vòng | val_HV |
|---|---|---|---|
| **`best_rep.pt`** (mạng chính, mặc định của mọi script) | val_REP: ΔHV khi thêm con của O2 vào 6 cha | 750 | 0,7548 |
| `best.pt` | val_HV | 550 | 0,7590 |
| `last.pt` | vòng cuối | 800 | 0,7532 |

`best_rep.pt` được chọn làm mạng chính vì cho kết quả tốt nhất khi chạy trong PPOPS ([bang_ket_qua.md](bang_ket_qua.md) bảng 6), không phải vì val_REP: val_REP không phản ánh đúng tác dụng trong PPOPS, lần huấn luyện sau nên dùng `--val-entry`. File checkpoint có lưu tham số huấn luyện (`train_args`).

Ba tùy chọn huấn luyện **mặc định tắt, chưa đánh giá** (checkpoint hiện tại không dùng): `--mb-mode lambda` (mỗi minibatch một λ), `--cor-beta` (phạt thay đổi chính sách khi gradient hai λ xung đột), `--oadm-coef` (học dự đoán biểu diễn trạng thái kế tiếp khi λ bị che). Chỉ dùng để thử xem chúng có làm mạng tốt hơn không (T4 trong [thuc_nghiem.md](thuc_nghiem.md)).

---

## 5. NSGA-II dùng mạng làm toán tử

Khi giải, mạng được **giữ cố định**. Cấu hình mặc định: quần thể `pop = 100`, `gen = 100`, `|Λ| = 101` điểm Das–Dennis, `ops = O1 … O5`.

### 5.1 Các toán tử

| Toán tử | Mạng? | Cách hoạt động |
|---|---|---|
| **O1** lấy mẫu | có | sinh lời giải mới từ π_θ; nửa số λ lấy ngẫu nhiên trong Λ, nửa còn lại nhắm vào vùng thưa của mặt Pareto (λ của điểm archive có crowding lớn, cộng nhiễu N(0, 0,05)) |
| **O2** phá–xây | có | xóa sortie trên ρ ~ U(0,2; 0,4) số cung của một cha, mạng xây lại phần đã xóa; xác suất 0,3 đột biến lộ trình xe trước khi phá |
| **O3** lai lộ trình | có | OX trên "giant tour" của hai cha, tách theo xe (sửa nếu vi phạm T), giữ sortie ở các cung còn tồn tại, mạng điền phần còn lại |
| **O4** tìm kiếm cục bộ Pareto | không | leo đồi (tối đa 20 bước) theo hàm vô hướng λ bằng các phép chèn / xóa / chuyển / hoán đổi / 2-opt nút trên sortie, và phép đổi lộ trình (xác suất 0,3 mỗi bước); mọi lời giải trung gian vào được archive cũng là con. 10% số lần gọi tăng cường điểm f1 lớn nhất của archive (λ = (0,99; 0,01)) |
| **O5** thang Pareto | không | từ một cha đã đánh bóng, đi tối đa 3 bước chèn tham lam (tăng f1 với năng lượng biên nhỏ nhất) và 3 bước xóa tham lam (giảm f2 với tổn thất f1 nhỏ nhất); mọi bước trung gian là con, lấp khoảng trống của mặt Pareto |

**Teacher forcing ở O2 và O3.** Phần được giữ lại của cha được áp dụng thẳng, mạng không can thiệp; các nút thuộc phần giữ lại bị khóa, nên mạng chỉ quyết định phần bị phá.

**Đánh bóng.** Mỗi con của O1–O3 có xác suất 0,5 được tối ưu lại: 2-opt/or-opt thứ tự bay của từng sortie, chuyển sortie sang cung rẻ hơn, chèn thêm nút nếu còn chỗ miễn phí năng lượng. Tập nút phục vụ không đổi; mạng chỉ cần chọn đúng tập nút và cấu trúc.

### 5.2 Các cơ chế phụ trợ

- **Archive** không giới hạn, chứa các điểm không trội đã gặp; HV báo cáo là HV của archive nên đơn điệu theo thế hệ. Lời giải trùng chữ ký bị loại.
- **Gán λ.** Trước mỗi thế hệ, mỗi cá thể được gán λ ∈ Λ tại đó nó cạnh tranh tốt nhất so với archive (vô hướng hóa `weighted`, khớp phần thưởng PPO). O2 dùng λ của cha; O3 dùng trung bình λ của hai cha; O4 dùng λ của cha.
- **Chọn cha theo lưới PFG** (`--mating pfg`, mượn từ PFG-MOEA). Mỗi mục tiêu chia thành GK = 10 ô; cha lấy đều theo ô (giải đấu rank–crowding trong ô), cặp cha của O3 ở hai ô kề nhau nên con nằm giữa hai cha. Nửa số cha của O4 lấy từ archive theo cùng lưới; cha của O5 một nửa từ archive theo crowding, một nửa từ quần thể.
- **Chọn toán tử thích nghi.** Xác suất chọn mỗi toán tử tỉ lệ với tỉ lệ con của nó vào được archive (có suy giảm 0,9 mỗi thế hệ, sàn 0,05). Mỗi thế hệ, `pop` con được phân cho các toán tử theo phân phối đa thức.
- **Chọn lọc môi trường** kiểu NSGA-II: xếp hạng không trội + crowding, giữ `pop` cá thể từ quần thể cũ và con.

### 5.3 Khởi tạo

Quần thể đầu gồm lời giải do mạng sinh ra (λ trải đều trong Λ, nửa tham lam, nửa lấy mẫu; lặp tới 6 vòng bù cho lời giải không khả thi hoặc trùng), cộng ~100 lời giải heuristic (sweep quanh kho + láng giềng gần nhất hoặc ngẫu nhiên, tỉ lệ nút phục vụ trải đều trong [0, 1]). Cờ `--no-init-net` bỏ phần do mạng sinh, chỉ giữ khởi tạo heuristic kiểu `moo`.

### 5.4 Mã giả

```
PPOPS(instance I, mạng π_θ đã huấn luyện, pop, gen, Λ):
    # --- khởi tạo ---
    P ← lời giải khả thi từ O1(Λ trải đều; tham lam + lấy mẫu)     # bỏ nếu --no-init-net
    H ← heuristic_init(I, pop)
    A ← archive không trội của (P ∪ H);   P ← chọn_lọc_NSGA2(P ∪ H, pop)
    selector ← OperatorSelector(O1..O5)

    for g = 1 .. gen:
        gán λ cho mỗi s ∈ P và s ∈ A (λ cạnh tranh tốt nhất so với A)
        n_o ← đa thức(pop, selector.probs)                          # số con của mỗi toán tử
        dựng lưới PFG trên P (và trên A cho O4)

        K ← ∅
        K += O1: lấy mẫu π_θ(·|I, λ)                    cho n_O1 giá trị λ (½ ngẫu nhiên, ½ vùng thưa)
        K += O2: phá ρ cung của cha, π_θ xây lại        cho n_O2 cha (chọn theo lưới)
        K += O3: OX hai cha ở ô kề nhau, π_θ điền       cho n_O3 cặp, λ_con = (λ_a + λ_b)/2
        K += O4: leo đồi theo λ + các lời giải trung gian vào được A     cho n_O4 cha
        với mỗi con của O1..O3: với xác suất 0,5, đánh bóng
        K += O5: thang chèn/xóa tham lam từ n_O5/7 cha (vùng thưa)

        K ← {k ∈ K : khả thi, chữ ký chưa gặp}
        với mỗi toán tử o: selector.update(o, |K_o|, #{k ∈ K_o vào được A});  selector.decay()
        A ← không_trội(A ∪ K)
        P ← chọn_lọc_NSGA2(P ∪ K, pop)                                # rank + crowding
    return A        # kiểm tra lại bằng bộ mô phỏng của moo (verify_solution)
```

Bộ mô phỏng của `moo` tính lại mục tiêu và tính khả thi của mọi lời giải; mặt Pareto cuối cùng được kiểm tra thêm một lần bằng `moo/utils.verify_solution`.

### 5.5 Lệnh chạy

```bash
cd rl
python ppo/train.py --out outputs/ppo/<tên>              # huấn luyện; mặc định lưu vào outputs/ppo/new
python ppo/solve.py --subfolder S/N10                    # PPO độc lập
python ppo/solve.py --subfolder S/N10 --nsga2            # PPOPS (NSGA-II + PPO, O1–O5)
```

### 5.6 Mở rộng: mạng dẫn đường O4 và O5 (`--guide p`, mặc định tắt)

Mạng chỉ là 3 trong 5 toán tử, nên mở rộng này cho mạng ảnh hưởng thêm lên O4 và O5. Không cần huấn luyện lại.

`ProbeEnv` áp dụng toàn bộ lời giải cha bằng teacher forcing, ghi lại quan sát tại mỗi sortie đang có ("mạng thêm nút nào nữa?") và tại mỗi cung chưa có sortie ("mở sortie mới bằng nút nào?"). Một lần chạy mạng cho ra xác suất có điều kiện của từng nút ở từng vị trí (`Prior`, nhớ đệm theo chữ ký và λ). O4: phép chèn nút / mở sortie mới lấy mẫu (vị trí, nút) theo xác suất đó với xác suất `p`. O5: nửa ứng viên chèn chọn theo xác suất của mạng, nửa còn lại theo giá trị như cũ.

**Kết quả.** Đo với các mạng trước R2 trên 18 cặp (S/N30 và L/N100): HV tăng +0,0026 với mạng đã học, nhưng cũng tăng +0,0021 với mạng ngẫu nhiên. Vì vậy lợi ích chủ yếu đến từ cơ chế chọn, không phải từ tri thức đã học, và không nên dùng `--guide` làm bằng chứng cho đóng góp của mạng. Chưa đo với R2.

---

## 6. Kết quả thực nghiệm

### 6.1 Thiết lập

- **Test**: S/N10, S/N20, S/N30 (1 xe), L/N100 (1 xe), L/N200 (2 xe); mỗi cỡ 15 instance (seed dữ liệu 42–46 × phân bố C, R, RC), không trùng dữ liệu huấn luyện.
- **Thuật toán so sánh**: NSGA-II, NSGA-III, MODE, MOEA/D, MOPSO, PFG-MOEA (thư mục `moo`, tham số mặc định). Mọi phương pháp: quần thể 100, 100 thế hệ.
- **Seed thuật toán**: 42–46 (5 seed), khác seed trong tên instance.
- **Chỉ số**: hypervolume (HV, lớn tốt) tính lại từ mặt Pareto đã lưu, `o1 = 1 − f1/F1_REF`, `o2 = f2/F2_REF`, điểm tham chiếu (1, 1), cùng cách cho mọi phương pháp.
- **Thống kê**: với mỗi instance lấy HV trung bình qua 5 seed, so cặp trên 15 instance; Wilcoxon hai phía, hiệu chỉnh Holm trong từng cỡ. Hòa khi HV lệch dưới 10⁻⁶. Độ lệch chuẩn là giữa các seed của HV trung bình qua instance.
- **Mạng**: R2, `rl/outputs/ppo/checkpoints/best_rep.pt`; O1–O5, khởi tạo bằng mạng, phép phá O2 mặc định (`arc`).
- Không có lỗi kiểm tra ràng buộc (`verify_errors = 0`) ở mọi lần chạy.

Nguồn: [rl/outputs/e1/e1_summary.md](../rl/outputs/e1/e1_summary.md), dựng bằng [rl/summarize_e1.py](../rl/summarize_e1.py). Bảng đầy đủ (IGD, so với MILP, L/N300): [bang_ket_qua.md](bang_ket_qua.md).

### 6.2 Huấn luyện

Hình 6 ô: [train_full.png](../rl/outputs/ppo/checkpoints/train_full.png), vẽ bằng `python rl/plot_log.py --full --window 10`.

HV tham lam trên validation tăng từ 0,667 (vòng 25) lên **0,7590** (vòng 550), sau đó dao động trong khoảng 0,753–0,759. UT tăng từ 0,301 lên 0,352. Entropy và KL giảm dần trong suốt quá trình.

Phần thưởng trung bình mỗi vòng dao động mạnh, vì mỗi vòng chỉ lấy 4 instance và trộn hai loại episode. HV validation mới là chỉ số theo dõi chính.

### 6.3 So sánh với các MOEA (cùng 100 thế hệ, 5 seed)

HV trung bình ± std giữa các seed. **Đậm** = tốt nhất.

| Cỡ | PPOPS | PFG-MOEA | NSGA-III | NSGA-II | MODE | MOEA/D | MOPSO |
|---|---|---|---|---|---|---|---|
| S/N10 | **0,9032** ± 0,0001 | 0,9020 ± 0,0001 | 0,9020 ± 0,0001 | 0,9020 ± 0,0001 | 0,9012 ± 0,0001 | 0,8991 ± 0,0003 | 0,8973 ± 0,0005 |
| S/N20 | **0,8408** ± 0,0000 | 0,8388 ± 0,0002 | 0,8382 ± 0,0002 | 0,8385 ± 0,0001 | 0,8352 ± 0,0002 | 0,8251 ± 0,0014 | 0,8241 ± 0,0003 |
| S/N30 | **0,7922** ± 0,0001 | 0,7899 ± 0,0002 | 0,7875 ± 0,0003 | 0,7877 ± 0,0003 | 0,7784 ± 0,0003 | 0,7678 ± 0,0022 | 0,7618 ± 0,0017 |
| L/N100 | **0,4163** ± 0,0008 | 0,4046 ± 0,0011 | 0,3937 ± 0,0013 | 0,3948 ± 0,0004 | 0,3751 ± 0,0012 | 0,3697 ± 0,0016 | 0,3662 ± 0,0018 |
| L/N200 | **0,9081** ± 0,0002 | 0,9005 ± 0,0008 | 0,8925 ± 0,0007 | 0,8930 ± 0,0007 | 0,8850 ± 0,0011 | 0,8783 ± 0,0011 | 0,8782 ± 0,0014 |

PPOPS đứng hạng 1 ở cả 5 cỡ. Khoảng cách tới đối thủ mạnh nhất:

| Cỡ | Đối thủ mạnh nhất | ΔHV | Thắng/thua | p (Holm) |
|---|---|---|---|---|
| S/N10 | NSGA-III | +0,0011 | 12/3 | 0,0035 |
| S/N20 | PFG-MOEA | +0,0020 | 15/0 | 0,0004 |
| S/N30 | PFG-MOEA | +0,0023 | 15/0 | 0,0004 |
| L/N100 | PFG-MOEA | +0,0117 | 15/0 | 0,0004 |
| L/N200 | PFG-MOEA | +0,0076 | 15/0 | 0,0004 |

Toàn bộ 30 so sánh (5 cỡ × 6 MOEA) có ý nghĩa sau Holm. PPOPS thắng 15/15 instance ở mọi so sánh, trừ PFG-MOEA, NSGA-II và NSGA-III ở S/N10 (đều 12/3; ba thuật toán này gần như ngang nhau ở cỡ đó).

**Theo phân bố** (HV trung bình; chỉ PPOPS và đối thủ mạnh nhất):

| Cỡ | PPOPS C / R / RC | Đối thủ mạnh nhất C / R / RC |
|---|---|---|
| S/N10 | 0,9084 / 0,9009 / 0,9002 | NSGA-III 0,9070 / 0,8998 / 0,8993 |
| S/N20 | 0,8614 / 0,8320 / 0,8292 | PFG-MOEA 0,8583 / 0,8299 / 0,8283 |
| S/N30 | 0,8239 / 0,7679 / 0,7848 | PFG-MOEA 0,8219 / 0,7651 / 0,7828 |
| L/N100 | 0,6667 / 0,2183 / 0,3639 | PFG-MOEA 0,6444 / 0,2170 / 0,3524 |
| L/N200 | 0,9287 / 0,8929 / 0,9028 | PFG-MOEA 0,9270 / 0,8831 / 0,8913 |

HV phụ thuộc mạnh vào phân bố (L/N100: C cao gấp khoảng 3 lần R). Ở L/N100, ưu thế trước PFG-MOEA chủ yếu đến từ C (+0,0223) và RC (+0,0115); ở R chỉ là +0,0013.

### 6.4 Đóng góp của mạng đã học (75 instance, 5 seed)

Cùng khung O1–O5, thay trọng số R2 bằng mạng khởi tạo ngẫu nhiên cùng kiến trúc (`--ckpt none --rand-feat v2`). Hiệu giữa hai cấu hình là đóng góp của việc huấn luyện. p hiệu chỉnh Holm trên 5 cỡ.

| Cỡ | PPOPS (R2) | Mạng ngẫu nhiên v2 | ΔHV | Thắng/thua/hòa | p (Holm) |
|---|---|---|---|---|---|
| S/N10 | 0,9032 | 0,9024 | +0,0008 | 14/0/1 | 0,0003 |
| S/N20 | 0,8408 | 0,8395 | +0,0014 | 15/0/0 | 0,0003 |
| S/N30 | 0,7922 | 0,7899 | +0,0023 | 15/0/0 | 0,0003 |
| L/N100 | 0,4163 | 0,4054 | **+0,0109** | 15/0/0 | 0,0003 |
| L/N200 | 0,9081 | 0,9042 | +0,0039 | 15/0/0 | 0,0003 |

**Cách đọc.**
- Đóng góp của mạng dương ở mọi cỡ, mọi phân bố và cả 5 seed.
- Ở S/N30 và L/N100, mạng ngẫu nhiên chỉ ngang PFG-MOEA (0,7899 và 0,7899; 0,4054 và 0,4046), nên ưu thế trước PFG-MOEA gần như hoàn toàn đến từ mạng đã học.
- Ở S/N10 và S/N20, khoảng 70% ưu thế trước đối thủ mạnh nhất đến từ mạng; ở L/N200 là khoảng một nửa. Phần còn lại đến từ khung O1–O5, archive và cách chọn cha PFG.

### 6.5 Thời gian chạy

Thời gian trung bình mỗi instance (giây, 5 seed):

| Cỡ | PPOPS | PFG-MOEA | NSGA-III | NSGA-II | MODE | MOEA/D | MOPSO |
|---|---|---|---|---|---|---|---|
| S/N10 | 47 | 22 | 6 | 17 | 3 | 3 | 6 |
| S/N20 | 67 | 48 | 10 | 25 | 5 | 4 | 10 |
| S/N30 | 85 | 83 | 15 | 47 | 7 | 6 | 16 |
| L/N100 | 118 | 54 | 33 | 35 | 16 | 15 | 25 |
| L/N200 | 711 | 692 | 431 | 433 | 208 | 202 | 297 |

PPOPS **chậm hơn** các MOEA ở cùng số thế hệ. Các lần chạy khác nhau về số tiến trình song song và tải máy, nên bảng chỉ cho bậc độ lớn. Chưa có thí nghiệm cùng thời gian chạy, nên chưa kết luận được PPOPS tốt hơn khi ngân sách thời gian bằng nhau.

### 6.6 Nhận xét

- **Cùng số thế hệ, PPOPS có HV cao nhất ở mọi cỡ thử nghiệm**, ổn định giữa các seed (std ≤ 0,0008) và có ý nghĩa thống kê trước cả sáu MOEA.
- **Mạng đã học đóng góp rõ nhất ở instance khó** (L/N100 phân bố C và RC); ở cỡ S, mặt Pareto gần bão hòa nên chênh lệch nhỏ.
- **Gần mặt Pareto chính xác ở cỡ nhỏ**: 99,98% HV chính xác ở S/N10 (15 instance) và 99,94% ở S/N20 (3 instance).
- **Hạn chế**: chậm hơn MOEA ở cùng số thế hệ; chưa so sánh cùng thời gian; chưa chạy PPOPS từ L/N300 trở lên và trên dữ liệu độ nhạy.

### 6.7 Lưu ý về nguồn số liệu

- **File kết quả.** PPOPS: `rl/outputs/compare/R2_o15` (seed 42) và `R2_o15_s43..46`; mạng ngẫu nhiên: `rand_v2_o15*`. MOEA: `moo/result_seeds` (cỡ S) và `rl/outputs/seeds5` (cỡ L). Trường `ckpt` ghi `R2_v2_repair/best_rep.pt`, là tên thư mục trước khi đổi thành `checkpoints/`.
- **Chọn mạng.** R2 `best_rep.pt` được chọn bằng 6 instance thuộc bộ test (S042_N30 và L042_N100, seed 42–44), nên kết quả ở S/N30 và L/N100 có thể hơi lạc quan.
- **Phiên bản code.** `moo/result` do code moo cũ hơn tạo ra, chỉ dùng cho bảng L/N300. NSGA-II và PFG-MOEA ở cỡ S đã được chạy lại ngày 26/12 (số trước đó lấy từ log của code cũ và thấp hơn), nên mọi MOEA trong các bảng trên chạy bằng cùng phiên bản code.
- **Chưa làm** (xem [thuc_nghiem.md](thuc_nghiem.md)): so sánh cùng thời gian (E3), mặt Pareto chính xác cho đủ S/N20 (E4), mở rộng quy mô (E5), độ nhạy theo số UAV và pin (E6), bỏ từng toán tử (E2b) và các biến thể huấn luyện (E7).
