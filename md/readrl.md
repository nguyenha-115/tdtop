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

### 2.2 Đặc trưng động của nút (6 chiều)

| Chỉ số | Giai đoạn 1 | Giai đoạn 2 |
|---|---|---|
| 0 | chưa thăm | còn phục vụ được |
| 1 | thời gian xe từ nút hiện tại / T | thời gian bay từ nút hiện tại / T × 10 |
| 2 | (thời gian nếu đi qua nút rồi về kho) / T | `E_j / θ`, cắt trong [0, 2] |
| 3 | 0 | thời gian xe bị kéo dài / thời gian còn dư, cắt trong [0, 2] |
| 4 | hợp lệ (mask) | hợp lệ (mask) |
| 5 | không còn chờ thăm | nút thông tin không còn phục vụ được |

Ở giai đoạn 2, "nút hiện tại" là nút vừa được chọn vào sortie, hoặc đầu cung `a` nếu sortie còn rỗng.

### 2.3 Đặc trưng toàn cục (12 chiều)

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

Chỉ số 3–8 bằng 0 ở giai đoạn 1; chỉ số 9 bằng 0 ở giai đoạn 2.

---

## 3. Kiến trúc mạng

d = 128, tổng cộng **913 153 tham số**:

| Khối | Cấu tạo | Tham số |
|---|---|---|
| Encoder | Linear(12→d), 3 lớp Transformer (8 head, FFN 512), LayerNorm | 596 736 |
| Khóa | Linear(6→d), 2 vector đặc biệt, embedding giai đoạn (dùng chung với ngữ cảnh) | 1 408 |
| Ngữ cảnh | MLP toàn cục (12→d→d), MLP ghép (5d→d→d) | 116 736 |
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
- **Khóa**: mỗi hành động có một vector khóa. Nút = vector tĩnh từ encoder + phép chiếu của 6 đặc trưng động, nên trạng thái mới được phản ánh mà không chạy lại encoder. `SPEC0`, `SPEC1` là hai vector học được cộng embedding giai đoạn; vì vậy `SPEC0` mang nghĩa "kết thúc xe" ở giai đoạn 1 và "đóng sortie" ở giai đoạn 2.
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

Mỗi vòng trong 500 vòng gồm bốn bước.

**Bước 1. Thu thập.** Chọn ngẫu nhiên 4 instance. Mỗi instance lấy 8 giá trị w1 ~ U(0, 1); mỗi λ chạy 4 quỹ đạo lấy mẫu, mỗi quỹ đạo một phép D4 khác nhau: 32 quỹ đạo / instance.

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
| Thu thập | `iters = 500`, `batch_inst = 4`, `n_traj = 32`, `baseline = group`, `group = 4` |
| Tối ưu | Adam, `lr = 1e-4` giảm cosine về `1e-5`, `epochs = 4`, `mb = 512`, `grad_clip = 1` |
| PPO | `clip = 0.2`, `vf_coef = 0.5`, `vclip = 0`, `target_kl = 0.03`, `ent = 0.01 → 0.003` |
| Critic | `gamma = 1`, `gae_lambda = 0.95`, `vf_detach` tự động |
| Mạng | `d = 128`, `layers = 3`, `heads = 8`, `ffn = 512` |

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
python ppo/train.py --out outputs/ppo/<tên>              # huấn luyện; không có --out sẽ ghi đè best.pt
python ppo/solve.py --subfolder S/N10                    # PPO độc lập
python ppo/solve.py --subfolder S/N10 --nsga2            # PPOPS (NSGA-II + PPO, O1–O5)
```

### 5.6 Mở rộng: mạng dẫn đường O4 và O5 (`--guide p`, mặc định tắt)

Mạng chỉ là 3 trong 5 toán tử, nên mở rộng này cho mạng ảnh hưởng thêm lên O4 và O5. Không cần huấn luyện lại.

`ProbeEnv` áp dụng toàn bộ lời giải cha bằng teacher forcing, ghi lại quan sát tại mỗi sortie đang có ("mạng thêm nút nào nữa?") và tại mỗi cung chưa có sortie ("mở sortie mới bằng nút nào?"). Một lần chạy mạng cho ra xác suất có điều kiện của từng nút ở từng vị trí (`Prior`, nhớ đệm theo chữ ký và λ). O4: phép chèn nút / mở sortie mới lấy mẫu (vị trí, nút) theo xác suất đó với xác suất `p`. O5: nửa ứng viên chèn chọn theo xác suất của mạng, nửa còn lại theo giá trị như cũ.

Khi tắt (mặc định), PPOPS cho đúng kết quả cũ (HV 0,90044, 26 điểm trên `S042_N10_R_R3`).

**Kết quả** (mạng `checkpoints/best.pt`, `--guide 0,5`, 15 instance mỗi cỡ, ΔHV so với PPOPS không mở rộng, thắng/thua theo instance, p Wilcoxon chưa hiệu chỉnh):

| Cỡ, seed | ΔHV | thắng/thua | p |
|---|---|---|---|
| S/N30, 42 | +0,0003 | 10/5 | 0,083 |
| L/N100, 42 | **+0,0036** | 13/2 | 0,026 |
| L/N100, 43 | +0,0031 | 13/2 | 0,007 |
| L/N100, 44 | +0,0029 | 12/3 | 0,018 |

Kiểm tra vai trò của mạng đã học ở L/N100 (seed 42):

| | ΔHV | thắng/thua | p |
|---|---|---|---|
| `--guide` với **mạng ngẫu nhiên** so với mạng ngẫu nhiên không `--guide` | +0,0011 | 12/3 | 0,064 |
| Mạng đã học − mạng ngẫu nhiên, không `--guide` | +0,0055 | 10/5 | 0,022 |
| Mạng đã học − mạng ngẫu nhiên, có `--guide` | **+0,0079** | 11/2 | 0,003 |

**Cách đọc.**
- Có ích ở L/N100, nhất quán qua 3 seed (+0,003 đến +0,004), chủ yếu ở phân bố C. Ở S/N30 ảnh hưởng không đáng kể.
- Mạng đã học quan trọng hơn khi có `--guide`: khoảng cách giữa mạng đã học và mạng ngẫu nhiên tăng từ +0,0055 lên +0,0079, và `--guide` mang lại gấp ba lần lợi ích khi mạng đã học (+0,0036) so với mạng ngẫu nhiên (+0,0011). Đây là bằng chứng trực tiếp cho thấy mạng đóng góp vào kết quả qua O4/O5.
- Giới hạn: mới thử S/N30 (một seed) và L/N100 (ba seed), chưa thử L/N200 và S/N10–N20; chưa hiệu chỉnh đa so sánh; `p` chưa thử ngoài 0,5; thời gian chạy không so sánh được vì tải máy khác nhau giữa các lần chạy (có thêm chi phí dựng prior).

---

## 6. Kết quả thực nghiệm

### 6.1 Thiết lập

- **Test**: S/N10, S/N20, S/N30 (1 xe), L/N100 (1 xe), L/N200 (2 xe); mỗi cỡ 15 instance (seed dữ liệu 42–46 × phân bố C, R, RC), không trùng dữ liệu huấn luyện.
- **Thuật toán so sánh**: NSGA-II, NSGA-III, MODE, MOEA/D, MOPSO, PFG-MOEA (thư mục `moo`, tham số mặc định). Mọi phương pháp: quần thể 100, 100 thế hệ.
- **Seed thuật toán**: 42–46 (5 seed), khác seed trong tên instance.
- **Chỉ số**: hypervolume (HV, lớn tốt) tính lại từ mặt Pareto đã lưu, `o1 = 1 − f1/F1_REF`, `o2 = f2/F2_REF`, điểm tham chiếu (1, 1), cùng cách cho mọi phương pháp.
- **Thống kê**: với mỗi instance lấy HV trung bình qua 5 seed, so cặp trên 15 instance; Wilcoxon hai phía, hiệu chỉnh Holm trong từng cỡ. Hòa khi HV lệch dưới 10⁻⁶. Độ lệch chuẩn là giữa các seed của HV trung bình qua instance.
- **Checkpoint**: `rl/outputs/ppo/checkpoints/best.pt`.
- Không có lỗi kiểm tra ràng buộc (`verify_errors = 0`) ở mọi lần chạy PPOPS đã kiểm tra.

Nguồn: [rl/outputs/e1/e1_summary.md](../rl/outputs/e1/e1_summary.md), dựng bằng [rl/summarize_e1.py](../rl/summarize_e1.py).

### 6.2 Huấn luyện

HV tham lam trên validation tăng từ 0,501 (vòng 25) lên **0,746** (vòng 450, được lưu làm `best.pt`) và dao động quanh 0,73–0,75 sau vòng 350. UT tăng từ 0,238 lên 0,352. Tỉ lệ lời giải không khả thi gần như luôn bằng 0 (một lần 0,8% ở vòng 125). KL giữa hai lần cập nhật 0,002–0,010 và tỉ lệ bị cắt giảm từ ~4% xuống ~2%; entropy giảm từ 2,3 xuống ~1,0–1,3. Tổng thời gian huấn luyện 500 vòng khoảng 7 900 s (~2,2 giờ).

Phần thưởng trung bình mỗi vòng dao động mạnh do mỗi vòng chỉ lấy 4 instance, nên HV validation mới là chỉ số theo dõi chính.

### 6.3 So sánh với các MOEA (cùng 100 thế hệ, 5 seed)

HV trung bình ± std giữa các seed. **Đậm** = tốt nhất.

| Cỡ | **PPOPS** | PFG-MOEA | NSGA-III | NSGA-II | MODE | MOEA/D | MOPSO |
|---|---|---|---|---|---|---|---|
| S/N10 | **0,9032** ± 0,0001 | 0,8977 ± 0,0001 | 0,9020 ± 0,0001 | 0,8977 ± 0,0001 | 0,9012 ± 0,0001 | 0,8991 ± 0,0003 | 0,8973 ± 0,0005 |
| S/N20 | **0,8407** ± 0,0000 | 0,8355 ± 0,0002 | 0,8382 ± 0,0002 | 0,8355 ± 0,0001 | 0,8352 ± 0,0002 | 0,8251 ± 0,0014 | 0,8241 ± 0,0003 |
| S/N30 | **0,7919** ± 0,0002 | 0,7869 ± 0,0003 | 0,7875 ± 0,0003 | 0,7852 ± 0,0005 | 0,7784 ± 0,0003 | 0,7678 ± 0,0022 | 0,7618 ± 0,0017 |
| L/N100 | **0,4120** ± 0,0009 | 0,4046 ± 0,0011 | 0,3937 ± 0,0013 | 0,3948 ± 0,0004 | 0,3751 ± 0,0012 | 0,3697 ± 0,0016 | 0,3662 ± 0,0018 |
| L/N200 | **0,9064** ± 0,0003 | 0,9005 ± 0,0008 | 0,8925 ± 0,0007 | 0,8930 ± 0,0007 | 0,8850 ± 0,0011 | 0,8783 ± 0,0011 | 0,8782 ± 0,0014 |

PPOPS đứng hạng 1 ở cả 5 cỡ. Khoảng cách tới đối thủ mạnh nhất (ΔHV TB, số instance thắng/thua trên 15, p sau Holm):

| Cỡ | Đối thủ mạnh nhất | ΔHV | Thắng/thua | p (Holm) |
|---|---|---|---|---|
| S/N10 | NSGA-III | +0,0012 | 13/2 | 0,0006 |
| S/N20 | NSGA-III | +0,0024 | 15/0 | 0,0004 |
| S/N30 | NSGA-III | +0,0045 | 15/0 | 0,0004 |
| L/N100 | PFG-MOEA | +0,0073 | 12/3 | 0,0026 |
| L/N200 | PFG-MOEA | +0,0059 | 15/0 | 0,0004 |

Toàn bộ 30 so sánh (5 cỡ × 6 MOEA) có ý nghĩa sau Holm. Với NSGA-II, PFG-MOEA, MOEA/D, MODE, MOPSO, PPOPS thắng 15/15 ở hầu hết cỡ; ngoại lệ là L/N100 (NSGA-II 14/1, NSGA-III 13/2, PFG-MOEA 12/3) và S/N10 với NSGA-III (13/2).

**Theo phân bố** (HV trung bình; chỉ PPOPS và đối thủ mạnh nhất):

| Cỡ | PPOPS C / R / RC | Đối thủ mạnh nhất C / R / RC |
|---|---|---|
| S/N10 | 0,9084 / 0,9011 / 0,9002 | NSGA-III 0,9070 / 0,8998 / 0,8993 |
| S/N20 | 0,8613 / 0,8316 / 0,8291 | NSGA-III 0,8577 / 0,8295 / 0,8275 |
| S/N30 | 0,8238 / 0,7679 / 0,7841 | NSGA-III 0,8196 / 0,7623 / 0,7805 |
| L/N100 | 0,6602 / 0,2174 / 0,3582 | PFG-MOEA 0,6444 / 0,2170 / 0,3524 |
| L/N200 | 0,9277 / 0,8911 / 0,9004 | PFG-MOEA 0,9270 / 0,8831 / 0,8913 |

HV phụ thuộc mạnh vào phân bố (L/N100: C cao gấp ~3 lần R). Ưu thế của PPOPS đồng đều theo phân lớp, nhưng **ở L/N100 phân bố R chỉ hơn PFG-MOEA 0,0004**, tức hai phương pháp gần như hòa ở đó; ưu thế của PPOPS ở L/N100 chủ yếu đến từ phân bố C.

### 6.4 Đóng góp của mạng đã học (seed 42, 75 instance)

Cùng khung O1–O5, thay trọng số mạng đã học bằng mạng khởi tạo ngẫu nhiên (`--ckpt none`). Hiệu giữa hai cấu hình là đóng góp của việc huấn luyện.

| Cỡ | PPOPS (mạng đã học) | O1–O5, mạng ngẫu nhiên | ΔHV | Thắng/thua (15) |
|---|---|---|---|---|
| S/N10 | 0,9031 | 0,9024 | +0,0007 | 12/2 |
| S/N20 | 0,8406 | 0,8394 | +0,0012 | 15/0 |
| S/N30 | 0,7921 | 0,7904 | +0,0016 | 15/0 |
| L/N100 | 0,4109 | 0,4054 | +0,0055 | 10/5 |
| L/N200 | 0,9069 | 0,9042 | +0,0028 | 15/0 |

Cấu hình cũ "không học" (`--ckpt none --ops O3 O4`, `rl_rand`) thấp hơn nữa (S/N30 0,7901; L/N100 0,3997; L/N200 0,9008).

**Cách đọc.** Việc huấn luyện mạng cho HV cao hơn nhất quán nhưng khá nhỏ (+0,0007 đến +0,0055). **Phần lớn ưu thế của PPOPS so với các MOEA đến từ khung toán tử O1–O5 cùng archive và chọn cha PFG**: mạng ngẫu nhiên trong khung này vẫn vượt PFG-MOEA ở S/N30 (0,7904 so với 0,7869) và L/N200 (0,9042 so với 0,9005). Chỉ có một seed cho phép so sánh này; chưa chạy các seed 43–46.

### 6.5 Thời gian chạy

Thời gian trung bình mỗi instance, seed 42:

| Cỡ | PPOPS | PFG-MOEA | NSGA-II |
|---|---|---|---|
| S/N10 | 86 s | 13 s | 13 s |
| S/N20 | 89 s | 30 s | 19 s |
| S/N30 | 86 s | 42 s | 25 s |
| L/N100 | 200 s | 54 s | 36 s |
| L/N200 | 1 159 s | 633 s | 244 s |

PPOPS **chậm hơn** các MOEA ở cùng số thế hệ, và nhiều số liệu trên chưa so sánh được trực tiếp: các lần chạy khác nhau dùng số tiến trình song song và tải máy khác nhau (ví dụ L/N100 của PPOPS mất 200 s ở lần chạy `ppoA2_o15` nhưng 104 s ở lần chạy `seeds5`). Vì vậy bảng này chỉ cho bậc độ lớn. Chưa có thí nghiệm cùng thời gian chạy, nên chưa kết luận được PPOPS tốt hơn khi ngân sách thời gian bằng nhau.

### 6.6 Nhận xét

- **Cùng số thế hệ, PPOPS có HV cao nhất ở mọi cỡ thử nghiệm**, ổn định giữa các seed (std ≤ 0,0009) và có ý nghĩa thống kê trước cả sáu MOEA.
- **Khoảng cách lớn nhất ở cỡ lớn so với các MOEA yếu** (L/N100: +0,037 đến +0,046 so với MODE, MOEA/D, MOPSO), nhưng **nhỏ so với PFG-MOEA** (+0,006 đến +0,007), vì PPOPS mượn cơ chế chọn cha của PFG-MOEA.
- **Mạng đã học giúp, nhưng khiêm tốn** (mục 6.4). Đây là điểm cần kiểm chứng thêm bằng 5 seed trước khi viết thành luận điểm chính.
- **Hạn chế**: chậm hơn MOEA ở cùng số thế hệ; chưa có so sánh cùng thời gian; chưa chạy trên cỡ L/N300 trở lên và trên dữ liệu độ nhạy.

### 6.7 Lưu ý về nguồn số liệu

- **Hai biến thể khởi tạo.** Nhóm S dùng `ppoA2_o15` và `ppoA2_o15_s43..46` (quần thể đầu có phần do mạng sinh). Nhóm L (L/N100, L/N200) lấy từ `rl/outputs/seeds5/ppo_o15`, chạy với `--no-init-net` (quần thể đầu chỉ khởi tạo heuristic). Hai nhóm chưa cùng cấu hình; kết quả seed 42 của hai biến thể khá sát (S/N30: 0,7921 và 0,7917; L/N100: 0,4109 và 0,4122; L/N200: 0,9069 và 0,9070).
- **Trường `ckpt`.** File kết quả `ppoA2_o15` ghi checkpoint `rl/outputs/ppo/runs2/A_base/best.pt`, còn các lần chạy `seeds5` ghi `rl/outputs/ppo/checkpoints/best.pt`. Tài liệu kịch bản cho rằng hai checkpoint tái lập đúng mặt Pareto trên `S042_N10_R_R3`; chưa kiểm tra trên toàn bộ.
- **Phiên bản code.** Seed 42 của NSGA-III, MODE, MOEA/D, MOPSO ở nhóm S lấy từ `moo/result` (code cũ hơn các seed còn lại). Với NSGA-II và PFG-MOEA, log seed 42 mới cho HV khác `moo/result` tới ~0,015.
- **Chưa làm** (xem [thuc_nghiem.md](thuc_nghiem.md)): so sánh cùng thời gian (E3), so với mặt Pareto chính xác (E4), mở rộng quy mô (E5), độ nhạy theo số UAV và pin (E6), ablation chi tiết từng toán tử (E2b) và các biến thể huấn luyện (E7).
