# Mạng chính sách học (Policy Network) cho MTD-TOP 


## 0. Mục tiêu và phạm vi

Mạng chính sách cần:

1. **Sinh lời giải khả thi** theo kiểu xây dựng tuần tự, với cơ chế mask bảo đảm khả thi thay vì phạt.
2. **Có điều kiện theo vector ưu tiên** $\lambda = (\lambda_1, \lambda_2)$ giữa $f_1$ (giá trị thông tin, max) và $f_2$ (năng lượng, min), để một mạng duy nhất phủ được toàn bộ mặt Pareto.
3. **Đóng vai trò toán tử** bên trong NSGA-II (khởi tạo quần thể, đột biến/sửa chữa có hướng dẫn), và được **cập nhật lại** từ các lời giải elite của NSGA-II 
4. **Tổng quát hóa** qua các instance khác nhau về $|N_1|, |V_2|, K, R_k, \theta, T$.

---

## 1. Phân tích cấu trúc bài toán (cơ sở cho thiết kế decoder)

### Mệnh đề 0 (Phân rã theo cung xe tải)

Với mọi lời giải khả thi của (38)–(60):

**(a) Mỗi sortie nằm gọn trên đúng một cung xe tải.** Nếu sortie $q \in Q_k$ cất cánh tại $i$ và thu hồi tại $j$ thì theo (48), $y_{ij}^k = 1$, tức $j$ là điểm dừng kế tiếp của $i$ trên lộ trình xe $k$.

**(b) Mỗi cung có tối đa $R_k$ sortie, và slot $m$ trên cung tương ứng với UAV $m$.** Theo (50)–(51), bằng quy nạp dọc lộ trình: khi xe tới $j$, mọi UAV cất cánh tại $i$ đã được thu hồi tại $j$, nên số UAV trên xe trước khi phóng tại $j$ luôn bằng $R_k$; do đó $\text{Lau}_j^k \le R_k$. Tổng số sortie của xe $k$ bị chặn bởi $|Q_k| = R_k \cdot s_{\max,k}$

**(c) Thời gian chờ và độ trễ là đại lượng cục bộ của cung.** Gọi $D_q = \sum t_{ij}^U x_{ij,q} + \sum s_i z_{iq}$ là thời lượng sortie $q$ (bay + phục vụ). Vì $t_q^L = \tau_{ik}^D$ (54) và $\tau_{jk}^A = \tau_{ik}^D + t_{ij}^G$ (52):

$$
t_q^W = \max\bigl(0,\ t_{ij}^G - D_q\bigr), \qquad
\Delta_{ij}^k := \tau_{jk}^D - \tau_{jk}^A = \max\Bigl(0,\ \max_{q \text{ trên } (i,j)} D_q - t_{ij}^G\Bigr)
$$

(lấy $t_q^W$ ở cận dưới của (57), là giá trị đạt được khi tối thiểu $f_2$; đặt xe không chờ thừa tại $j$ vì chờ thừa không cải thiện mục tiêu nào).

**(d) Ràng buộc thời hạn (58) tương đương một "ngân sách trễ" theo xe.** Gọi $D_k^{\text{truck}} = \sum_{(i,j) \in \text{route}_k} t_{ij}^G$ là thời gian chạy thuần của xe $k$. Khi đó

$$
\tau_{0'k}^D \le T \iff \sum_{(i,j) \in \text{route}_k} \Delta_{ij}^k \le \sigma_k := T - D_k^{\text{truck}}
$$

và $t_q^A \le T$ được thỏa tự động vì $t_q^A \le \tau_{jk}^D \le \tau_{0'k}^D$.

**(e) Hai mục tiêu cộng tính theo sortie.** $f_1 = \sum_q \sum_i p_i z_{iq}$, $f_2 = \sum_q E_q$ với

$$
E_q = c_{fly} \sum_{(i,j)} d_{ij}^{\text{Euclid}} x_{ij,q} + P^{srv} \sum_i s_i z_{iq} + P^{hover} \max(0, t_{ij}^G - D_q),
$$

trong đó $c_{fly}$ = `E_FLY_WH_PER_KM` $= P^{fly}(v^U)/v^U$ (nhất quán với (1)–(2) vì UAV bay vận tốc không đổi).

### Hệ quả cho thiết kế

- **Không cần quyết định "điểm thu hồi"** cho UAV: điểm thu hồi luôn là điểm dừng kế tiếp của xe
- **Khi đã biết lộ trình xe**, phần UAV phân rã thành các bài toán con theo cung, chỉ ghép nối với nhau qua: (i) mỗi nút thông tin phục vụ $\le 1$ lần, (ii) ngân sách trễ $\sigma_k$, (iii) ngân sách sortie $|Q_k|$.
- **Phần thưởng dày đặc chính xác**: có thể trả $p_v$ ngay khi phục vụ $v$ và trả $-E_q$ ngay khi sortie kết thúc, không cần xấp xỉ.

→ Thiết kế chọn **giải mã hai pha**: Pha A xây lộ trình xe tải, Pha B lấp sortie lên từng cung với ngân sách trễ đã biết chính xác.

---

## 2. Mô hình hóa MDP

### 2.1 Tổng quan

Một episode = xây dựng một lời giải hoàn chỉnh cho một instance $I$ dưới một ưu tiên $\lambda$:

```
Pha A (định tuyến xe):  xe 1 → chọn nút đường bộ ... → END → xe 2 → ... → xe K
Pha B (lấp sortie):     với mỗi cung (i,j) theo thứ tự sự kiện, với slot m = 1..R_k:
                        chọn nút thông tin v1, v2, ... → STOP
```

Độ dài episode $H \le |N_1| + K + |V_2| + \sum_k (\#\text{cung}_k)(R_k + 1)$.

### 2.2 Pha A - định tuyến xe tải

| Thành phần | Định nghĩa |
|---|---|
| Trạng thái $s^A_t$ | xe hiện tại $k$; nút hiện tại $i$; tập nút đường bộ chưa thăm $U \subseteq N_1$; thời gian chạy thuần $t_k$; chỉ báo xe cuối |
| Hành động | chọn $j \in U$ hoặc `END` (đi về $0'$, chuyển sang xe $k+1$) |
| Chuyển trạng thái | $t_k \leftarrow t_k + t_{ij}^G$, $U \leftarrow U \setminus \{j\}$, $i \leftarrow j$ |

**Mask Pha A:**

- $j \in U$ hợp lệ nếu $t_k + t_{ij}^G + \text{LB}(j, U \setminus \{j\}) \le T$, với cận dưới rẻ
  $\text{LB}(j, S) = \max\bigl(t_{j0'}^G,\ \max_{u \in S} (t_{ju}^G + t_{u0'}^G)\bigr)$ khi xe hiện tại là xe cuối, và $\text{LB}(j, S) = t_{j0'}^G$ nếu không.
- `END` bị cấm nếu $k$ là xe cuối và $U \neq \emptyset$ (bảo đảm (40)).
- Xe đi thẳng $0 \to 0'$ là hợp lệ (cung $(0, 0') \in A^T$ trong code): xe "đứng tại kho" và chỉ phóng UAV từ kho. Nếu Pha B không gán sortie cho cung này thì tương đương xe không được dùng ($w_0^k = 0$).

**Ngõ cụt:** nếu tất cả hành động bị mask mà $U \neq \emptyset$ (chỉ có thể xảy ra ở xe cuối khi $T$ rất chặt), áp dụng sửa chữa *cheapest insertion* các nút còn lại vào xe có $\sigma_k$ lớn nhất; nếu vẫn vi phạm thì đánh dấu episode không khả thi (loại khỏi baseline và ghi nhận vào chỉ số "tỉ lệ không khả thi").

Kết thúc Pha A ta biết $\text{route}_k$, $D_k^{\text{truck}}$ và $\sigma_k$ cho mọi $k$.

### 2.3 Pha B - lấp sortie lên các cung

**Thứ tự xử lý cung:** hướng sự kiện - luôn chọn xe có thời điểm rời nút hiện tại nhỏ nhất (tính cả trễ đã phát sinh), xử lý cung kế tiếp của xe đó. Cách này để các xe "cạnh tranh" nút thông tin theo đúng trình tự thời gian thực.

| Thành phần | Định nghĩa |
|---|---|
| Trạng thái $s^B_t$ | cung hiện tại $(i,j)$ của xe $k$; slot $m \in \{1..R_k\}$; đường bay dở $(i, v_1, \dots, v_\ell)$; $D$ và năng lượng tích lũy của sortie dở; $\Delta$ hiện tại của cung; ngân sách trễ còn lại $\sigma_k$; ngân sách sortie còn lại $b_k$; tập nút thông tin đã phục vụ $S$ |
| Hành động | chọn $v \in V_2 \setminus S$ hoặc `STOP` |
| Chuyển trạng thái | thêm $v$ vào đường bay; cập nhật $D$, năng lượng, $S$ |

Khi `STOP`:
- nếu đường bay rỗng → slot không dùng; **đóng luôn cung** (các slot sau cũng không dùng — tương ứng phá đối xứng (46));
- nếu không rỗng → chốt sortie, tính $E_q$ đầy đủ (gồm năng lượng chờ), cập nhật $\Delta_{ij}$, $\sigma_k$, $b_k \leftarrow b_k - 1$, sang slot $m+1$ (hoặc sang cung khác nếu $m = R_k$ hoặc $b_k = 0$).

**Mask Pha B (kiểm tra "nếu dừng ngay sau $v$"):** với đường bay hiện tại kết thúc tại $c$ và thời lượng $D$, xét $D' = D + t_{cv}^U + s_v + t_{vj}^U$:

1. $v \notin S$ — ràng buộc (42);
2. năng lượng: $E^{\text{fly}}_{\text{prefix}} + c_{fly}(d_{cv} + d_{vj}) + E^{\text{srv}}_{\text{prefix}} + P^{srv} s_v + P^{hover}\max(0, t_{ij}^G - D') \le \theta$ — ràng buộc (59)–(60);
3. thời gian: $\max(0, \max(D_{\max}^{\text{cung}}, D') - t_{ij}^G) - \Delta_{ij}^{\text{hiện tại}} \le \sigma_k$ — ràng buộc (58) qua Mệnh đề 0(d);
4. ngân sách sortie $b_k \ge 1$ (chỉ áp dụng khi mở sortie mới, tức đường bay đang rỗng).

`STOP` luôn hợp lệ. Do mỗi tiền tố được giữ lại đều khả thi nếu dừng, Pha B **không bao giờ rơi vào ngõ cụt**.

> **Lưu ý:** năng lượng không đơn điệu theo số nút (thêm nút làm tăng năng lượng bay/phục vụ nhưng giảm năng lượng chờ nếu $P^{fly} < P^{hover}$, điều thường gặp ở UAV cánh quay ở vận tốc hành trình). Mask "dừng ngay sau $v$" là điều kiện **đủ** cho khả thi, nên có thể loại một số ít đường bay mà tiền tố vi phạm nhưng toàn bộ lại khả thi. Đây là đánh đổi có chủ ý để giữ tính không-ngõ-cụt; các trường hợp này có thể được NSGA-II tìm lại bằng toán tử tìm kiếm cục bộ (Mục 6.3).

### 2.4 Phần thưởng

Phần thưởng vector theo từng bước (chính xác nhờ Mệnh đề 0(e)):

$$
\mathbf{r}_t = \bigl(r^{(1)}_t,\ r^{(2)}_t\bigr) =
\begin{cases}
(p_v,\ 0) & \text{khi chọn nút thông tin } v,\\
(0,\ -E_q) & \text{khi STOP chốt sortie } q,\\
(0,\ 0) & \text{các bước khác},
\end{cases}
\qquad
\sum_t \mathbf{r}_t = (f_1,\ -f_2).
$$

Cách vô hướng hóa theo $\lambda$ trình bày ở Mục 4.

## 3. Kiến trúc mạng

### 3.1 Đặc trưng đầu vào (lấy từ JSON instance)

Chuẩn hóa: tọa độ chia cho kích thước miền $L$ (max cạnh bounding box), thời gian chia $T$, năng lượng chia $\theta$.

**Đặc trưng nút** ($x_i \in \mathbb{R}^{d_x}$):

| Loại nút | Đặc trưng 
|---|---|
| Kho $0$ / $0'$ | tọa độ; one-hot loại |
| Đường bộ $N_1$ | tọa độ; $t^G_{0i}/T$; $t^G_{i0'}/T$; one-hot loại |
| Thông tin $V_2$ | tọa độ; $p_i/\max p$; $s_i/T$; $P^{srv}s_i/\theta$; $\min_{a \in V_1} d^{\text{Euclid}}_{ai}/L$; năng lượng sortie đơn tối thiểu $\min_{(a,b)\in A^T}\, e(a\!\to\! i\!\to\! b)/\theta$; one-hot loại |

**Đặc trưng cạnh** $e_{ij}$ (dùng làm bias attention, Mục 3.2): $[\,t^G_{ij}/T \cdot \mathbb{1}_{i,j \in V_1},\ t^U_{ij}/T,\ e^{fly}_{ij}/\theta,\ \text{one-hot cặp loại}(i,j)\,]$.

**Đặc trưng toàn cục** $g$: $[K,\ \bar R,\ \max R,\ \theta,\ T,\ v^G,\ v^U,\ c_{fly},\ P^{srv},\ P^{hover},\ \bar s_{\max}]$

**Đặc trưng xe** $x^{\text{truck}}_k$: $[R_k/\max R,\ s_{\max,k},\ |Q_k|/\max_k|Q_k|,\ k/K]$ - xử lý được `UAVS_PER_TRUCK` không đồng nhất.

### 3.2 Encoder: Transformer dị thể có bias cạnh

```
h_i^(0) = W_type(i) · x_i + W_g · MLP(g)          # chiếu theo loại nút + nhúng ngữ cảnh instance
for l = 1..L:
    a_ij^(h) = <W_Q^h h_i, W_K^h h_j>/sqrt(d_k) + φ^h(e_ij)     # φ: MLP 2 lớp → 1 scalar / head
    h_i ← Norm(h_i + Σ_h softmax_j(a_ij^(h)) W_V^h h_j)
    h_i ← Norm(h_i + FFN(h_i))
```

- **Bias cạnh $\phi(e_{ij})$**: bài toán tồn tại 2 hệ đo khác nhau (Manhattan cho xe, Euclid cho UAV), tọa độ thô không đủ để mạng suy ra cả hai một cách chính xác.
- Chiếu theo loại nút ($W_{\text{type}}$) thay cho một ma trận chung, vì nút đường bộ và nút thông tin mang ngữ nghĩa khác nhau.
- `Norm` = Instance Norm hoặc RMSNorm.
- Đầu ra: $h_i \in \mathbb{R}^d$; nhúng đồ thị theo loại $\bar h^{\text{road}} = \text{mean}_{i \in V_1} h_i$, $\bar h^{\text{info}} = \text{mean}_{i \in V_2} h_i$.
- Encoder chạy **một lần** mỗi instance, dùng chung cho mọi $\lambda$ và mọi mẫu (tiết kiệm khi sinh quần thể NSGA-II).

### 3.3 Điều kiện hóa theo ưu tiên $\lambda$

Thay vì phải huấn luyện hàng chục mạng nơ-ron khác nhau cho từng mức ưu tiên, thiết kế này chỉ dùng một mạng duy nhất và điều khiển hành vi của nó bằng kỹ thuật FiLM (Feature-wise Linear Modulation):

$$
(\gamma, \beta) = \text{MLP}_\lambda(\lambda), \qquad \tilde q = \gamma \odot q + \beta
$$

Mạng đưa vector 2 chiều $\lambda$ qua một mạng MLP nhỏ để sinh ra hai vector hệ số điều chỉnh là $\gamma$ (co giãn) và $\beta$ (tịnh tiến). Sau đó, nó biến đổi trực tiếp vector truy vấn ($q$ - đại diện cho trạng thái và ý định chọn bước đi tiếp theo) của cả Decoder A và Decoder B thông qua phép nhân từng phần tử ($\odot$) và phép cộng.

Tại sao chỉ áp dụng FiLM ở Decoder mà không áp dụng ở Encoder?
- Về mặt ngữ nghĩa: Bản đồ và khoảng cách vật lý (Encoder) là khách quan, không phụ thuộc vào việc bạn muốn tiết kiệm pin hay muốn lấy nhiều điểm. Chỉ có chiến lược ra quyết định (Decoder) mới thay đổi theo $\lambda$ (ví dụ: khi $\lambda_2$ lớn, Decoder B sẽ ưu tiên chọn các nút gần để tiết kiệm pin thay vì bay xa lấy nhiều điểm).   
- Về mặt tính toán: Giữ Encoder độc lập với $\lambda$ giúp bảo toàn tính chất "chạy 1 lần dùng chung" đã nêu ở mục 3.2.

### 3.4 Decoder A - con trỏ chọn nút đường bộ

Xây dựng vecto ngữ cảnh:

- Tại mỗi bước quyết định t, mạng tổng hợp toàn bộ trạng thái thành một vecto ngữ cảnh:

$$
c^A_t = W_c^A\,[\,\bar h^{\text{road}};\ \bar h^{\text{info}};\ h_{\text{cur}};\ h^{\text{truck}}_k;\ \psi^A(s^A_t)\,]
$$

với $h^{\text{truck}}_k = \text{MLP}(x^{\text{truck}}_k)$ và đặc trưng động
$\psi^A = [\,t_k/T,\ |U|/|N_1|,\ \mathbb{1}_{\text{xe cuối}},\ \text{số xe còn lại}/K\,]$.

Tính xác suất chọn điểm đến tiếp theo (tính logit):

1. Điều kiện hóa & Glimpse: Vector ngữ cảnh $c^A_t$ được biến đổi qua $\text{FiLM}_\lambda$ để mang theo ưu tiên $\lambda$, sau đó thực hiện cơ chế chú ý (MHA) lên tập các nút đường bộ chưa thăm $U$ và nút kết thúc END (biểu diễn bằng $h_{0'} + e_{\text{END}}$) để tạo ra vector truy vấn tổng hợp $g$: $g = \text{MHA}(\text{FiLM}_\lambda(c^A_t),\ \{h_j\}_{j \in U \cup \{\text{END}\}})$
2. Cơ chế Pointer: $u_j = C \tanh\bigl(\langle W_q g, W_k h_j\rangle / \sqrt{d}\bigr)$, $C = 10$
3. $\pi_\theta(j \mid s^A_t, \lambda) = \text{softmax}_j(u_j + \log \text{mask}_j)$

Token `END` = $h_{0'} + e_{\text{END}}$ (vector học được).

**Lý do mạng vẫn "nhìn thấy" UAV khi định tuyến xe:** $\bar h^{\text{info}}$ trong ngữ cảnh và các lớp attention của encoder (nút đường bộ attend tới nút thông tin qua bias $t^U, e^{fly}$) cho phép decoder A ưu tiên đi qua vùng có nhiều nút thông tin giá trị cao; tín hiệu học đến từ phần thưởng cuối của Pha B.

### 3.5 Decoder B - con trỏ chọn nút thông tin

Sau khi Pha A chốt xong lộ trình của tất cả các xe, Decoder B sẽ duyệt qua từng cung đường $(i, j)$ theo trình tự thời gian thực, mở từng "slot" $m \in \{1..R_k\}$ (tương ứng với từng UAV trên xe) và lần lượt chọn các nút thông tin $v$ để tạo thành đường bay (sortie) trước khi chọn STOP.   

**Ngữ cảnh:**

$$
c^B_t = W_c^B\,[\,\bar h^{\text{info}};\ h_i;\ h_j;\ h_{\text{last}};\ e^{\text{slot}}_m;\ h^{\text{truck}}_k;\ \psi^B(s^B_t)\,]
$$

- $h_i, h_j$: nhúng điểm cất cánh và thu hồi (cung hiện tại);
- $h_{\text{last}}$: nút cuối của đường bay dở (bằng $h_i$ khi đường bay rỗng);
- $e^{\text{slot}}_m$: nhúng slot học được;
- $\psi^B = [\,D/T,\ E_{\text{prefix}}/\theta,\ t^G_{ij}/T,\ \Delta_{ij}/T,\ \sigma_k/T,\ b_k/|Q_k|,\ |S|/|V_2|,\ \text{tiến độ lộ trình}\,]$.

**Khóa động cho nút thông tin** (giống ý tưởng dynamic features của Nazari et al.): với mỗi $v \in V_2$, tính véc-tơ $O(1)$

$$
\xi_v = \Bigl[\,\mathbb{1}_{v \in S},\ \tfrac{t^U_{cv}}{T},\ \tfrac{D'_v - D}{T},\ \tfrac{\Delta E_v}{\theta},\ \tfrac{\theta - E'_v}{\theta},\ \tfrac{\sigma_k - \delta\Delta_v}{T},\ \tfrac{p_v}{\max p}\,\Bigr]
$$

($D'_v, E'_v$: thời lượng và năng lượng nếu dừng ngay sau $v$; $\delta\Delta_v$: phần trễ tăng thêm). Khóa: $k_v = W_k h_v + W_\xi\, \xi_v$. Chi phí mỗi bước $O(|V_2| d)$.

**Logit:** giống decoder A (glimpse → con trỏ $C\tanh$ → masked softmax), với token `STOP` = $h_j + e_{\text{STOP}}$.

Các đặc trưng "biên năng lượng" và "biên trễ" trong $\xi_v$ giúp mạng học được đánh đổi $f_1$–$f_2$: với $\lambda_2$ lớn, mạng nên ưu tiên nút có $\Delta E_v/p_v$ nhỏ và nên chọn đường bay có $D_q \approx t^G_{ij}$ (năng lượng chờ $\approx 0$).

### 3.6 Tính bất biến và tăng cường dữ liệu

Nhóm dihedral $D_4$ (8 phép: 4 phép quay $90°$ và 4 phép đối xứng trục/chéo) quanh tâm miền **bảo toàn đồng thời khoảng cách Manhattan và Euclid**. Vì vậy mọi đặc trưng cạnh, mọi $t^G, t^U, e^{fly}$ và cả hai mục tiêu bất biến dưới $D_4$. Dùng 8 bản tăng cường này:

- khi huấn luyện: tăng cỡ nhóm cho baseline chia sẻ;
- khi suy luận: 8 lần giải mã cho mỗi $\lambda$, giữ các lời giải không bị trội.

(Lưu ý: phép quay góc bất kỳ k bảo toàn Manhattan, nên không dùng.)

### 3.7 Kích thước đề xuất

| Thành phần | Giá trị |
|---|---|
| $d$ (embedding) | 128 |
| Số lớp encoder $L$ | 6 |
| Số head | 8 |
| FFN hidden | 512 |
| MLP bias cạnh $\phi$ | $d_e \to 32 \to 8$ (1 scalar/head) |
| MLP FiLM | $2 \to 64 \to 2d$ |
| Hằng số clip $C$ | 10 |

---

## 4. Vô hướng hóa đa mục tiêu

Chuẩn hóa về dạng tối thiểu hóa trên $[0,1]$:

$$
\hat f_1 = 1 - \frac{f_1}{P_{\text{tot}}},\quad P_{\text{tot}} = \sum_{i \in V_2} p_i; \qquad
\hat f_2 = \frac{f_2}{E_{\text{ref}}},\quad E_{\text{ref}} = \theta \sum_k |Q_k|
$$

($E_{\text{ref}}$ là cận trên của $f_2$).

**Tchebycheff (mặc định):**
$G_\lambda(\tau) = -\max\bigl(\lambda_1 (\hat f_1 - z_1^*),\ \lambda_2 (\hat f_2 - z_2^*)\bigr)$, $z^* = (-\epsilon, -\epsilon)$.
Ưu điểm: đạt được cả phần lõm của mặt Pareto. Nhược điểm: không cộng tính → chỉ dùng phần thưởng cuối episode.

**Tổng có trọng số (phương án phụ):**
$G_\lambda(\tau) = \lambda_1 f_1/P_{\text{tot}} - \lambda_2 f_2 / E_{\text{ref}}$, cộng tính → dùng được phần thưởng dày đặc ở 2.4. Chỉ phủ được bao lồi của mặt Pareto.

> **Lưu ý về hình dạng mặt Pareto:** $f_1$ nhận giá trị nguyên (vì $p_i$ nguyên — `int(nd["p"])` trong code), nên mặt Pareto là tập điểm rời rạc dạng bậc thang, có không quá $P_{\text{tot}} + 1$ điểm. Điểm $(f_1, f_2) = (0, 0)$ (không dùng UAV) luôn thuộc mặt Pareto.

Phân phối huấn luyện: $\lambda \sim \text{Dirichlet}(1, 1)$. Suy luận: tập trọng số Das–Dennis đều $\Lambda = \{(i/M, 1 - i/M)\}_{i=0}^{M}$, $M = 100$.

---

## 5. Huấn luyện chính sách độc lập (pre-training)

### 5.1 Dữ liệu

Bộ sinh instance mô phỏng phân phối của `../data/data/` (cùng loại phân bố tọa độ, cùng dải $p_i$, `s_min`, $\theta$, $T$). Curriculum theo kích thước: N10 → N20 → N50 → N100, mỗi giai đoạn khởi tạo từ checkpoint giai đoạn trước.

### 5.2 Mục tiêu tối ưu: Policy gradient có ràng buộc KL

Với mỗi batch $B$ instance, mỗi instance lấy $n_\lambda$ ưu tiên, mỗi cặp $(I,\lambda)$ sinh $N$ quỹ đạo (8 tăng cường $D_4$ × $N/8$ mẫu):

$$
A^{(n)} = G_\lambda(\tau^{(n)}) - \frac{1}{N}\sum_{n'=1}^N G_\lambda(\tau^{(n')}) \qquad \text{(baseline chia sẻ, POMO)}
$$

$$
\mathcal{L}_{\text{RL}}(\theta) = -\,\mathbb{E}\Bigl[\sum_t \min\bigl(\rho_t A,\ \text{clip}(\rho_t, 1 \pm \epsilon) A\bigr)\Bigr]
- c_H\, \mathcal{H}(\pi_\theta),
\qquad \rho_t = \frac{\pi_\theta(a_t|s_t,\lambda)}{\pi_{\text{old}}(a_t|s_t,\lambda)}
$$

với $\hat\kappa(\theta) = \frac{1}{|\mathcal{D}|}\sum_{\tau \in \mathcal{D}} \sum_t \text{KL}\bigl(\pi_{\text{old}}(\cdot|s_t)\,\|\,\pi_\theta(\cdot|s_t)\bigr)$ là **KL cấp quỹ đạo** (tổng theo bước, không phải trung bình theo bước). $\beta_{\text{KL}}$ điều chỉnh thích nghi để $\hat\kappa \approx \kappa_{\text{target}}$.

KL theo bước được tính **chính xác** (không ước lượng bằng mẫu) vì hai phân phối có cùng mask và cùng tập hành động hữu hạn.

---

## 6. Tích hợp với NSGA-II

### 6.1 Biểu diễn lời giải

Một cá thể = (Pha A: dãy lộ trình xe, nối thành "giant tour" có ký hiệu phân tách xe) + (Pha B: danh sách sortie gán theo cung). Mỗi cá thể có một **quỹ đạo chính tắc** $\tau(s)$ để tính $\log \pi_\theta(\tau(s))$:

- xe theo thứ tự $k = 1..K$;
- cung theo thứ tự sự kiện (2.3);
- trên một cung, sortie sắp theo id nút thông tin đầu tiên tăng dần;
- trong sortie, nút theo thứ tự bay.

### 6.2 Gán ưu tiên cho lời giải

Mỗi lời giải $s$ trong archive được gán $\lambda(s) = \arg\max_{\lambda \in \Lambda} \bigl[G_\lambda(s) - \max_{s' \in \mathcal{A}} G_\lambda(s')\bigr]$ (trọng số mà $s$ "gần tốt nhất" so với archive, kiểu liên kết của MOEA/D). Dùng cho chưng cất elite và cho toán tử sửa chữa.

### 6.3 Toán tử biến đổi

| Toán tử | Mô tả | Vai trò |
|---|---|---|
| **O1 - Lấy mẫu chính sách** | sinh lời giải mới từ $\pi_\theta(\cdot \mid I, \lambda)$, $\lambda$ ngẫu nhiên hoặc nhắm vào vùng thưa của mặt Pareto (khoảng cách crowding lớn) | khám phá toàn cục |
| **O2 - Phá–xây có hướng dẫn** | giữ Pha A của cha; xóa sortie trên một tỉ lệ $\rho$ cung; giải mã lại Pha B với *teacher forcing* cho phần giữ lại và lấy mẫu từ $\pi_\theta(\cdot\mid\lambda(s))$ cho phần bị xóa | khai thác cục bộ có học |
| **O3 - Lai ghép lộ trình** | OX trên giant tour của hai cha → tách lại theo xe (sửa nếu vi phạm $T$) → giải mã Pha B bằng $\pi_\theta$, giữ nguyên sortie của các cung còn tồn tại | kết hợp cấu trúc xe |
| **O4 - Tìm kiếm cục bộ** | 2-opt trong sortie, chuyển/hoán đổi nút giữa các sortie, chèn nút chưa phục vụ, rút ngắn sortie để giảm chờ; kiểm khả thi bằng simulator | tinh chỉnh, bù cho mask bảo thủ ở 2.3 |

Xác suất chọn toán tử cập nhật thích nghi theo tỉ lệ sinh con không bị trội (adaptive operator selection).

Teacher forcing chỉ ép hành động mà mask hiện tại còn cho phép; nếu một sortie giữ lại bị mask chặn (do O3 đổi $\sigma_k$, hoặc cha từ O4), bỏ sortie đó, trả nút về tập chưa phục vụ và để $\pi_\theta$ lấp lại

### 6.4 Cập nhật chính sách từ elite

$$
\mathcal{L}(\theta) = \mathcal{L}_{\text{RL}}(\theta)
\;+\; \alpha\, \underbrace{\Bigl(-\frac{1}{|\mathcal{E}|}\sum_{s \in \mathcal{E}} \log \pi_\theta\bigl(\tau(s) \mid I, \lambda(s)\bigr)\Bigr)}_{\mathcal{L}_{\text{elite}} \;=\; \text{KL}(q_{\mathcal{E}} \| \pi_\theta) + \text{const}}
$$

với $\mathcal{E}$ = front hạng 1 hiện tại của archive. Ràng buộc trust-region $\hat\kappa(\theta) \le \delta$ áp dụng cho toàn bộ $\mathcal{L}$.

Chỉ đưa vào $\mathcal{L}_{\text{elite}}$ những elite có toàn bộ quỹ đạo chính tắc hợp lệ dưới mask (kiểm bằng một lượt replay); elite còn lại vẫn nằm trong archive. $M$ ở Mệnh đề 5 là số elite sau lọc.

### 6.5 Thuật toán tổng thể: KL-NSGA-II-RL

```
Đầu vào: instance I, π_θ đã pre-train, N_pop, G, tập trọng số Λ, chu kỳ cập nhật U, bán kính δ
1.  Encode I một lần: {h_i} ← Encoder(I)
2.  P_0 ← N_pop lời giải: greedy + sampling từ π_θ(·|I,λ), λ ∈ Λ, 8 tăng cường D4
3.  A ← ND(P_0)                                   # archive không bị trội, không giới hạn kích thước
4.  for g = 1..G:
5.      O ← ∅
6.      while |O| < N_pop:
7.          o ← chọn toán tử ∈ {O1, O2, O3, O4} theo xác suất thích nghi
8.          chọn cha bằng binary tournament (rank, crowding); áp dụng o → con c
9.          O ← O ∪ {c}
10.     tính (f1, f2) cho O bằng simulator (Mệnh đề 0)
11.     P_g ← NSGA2-Select(P_{g−1} ∪ O, N_pop)     # non-dominated sort + crowding distance
12.     A ← ND(A ∪ O)
13.     if g mod U = 0 (chế độ online):
14.         E ← front hạng 1 của A; gán λ(s) cho s ∈ E
15.         π_old ← π_θ
16.         cập nhật θ bằng vài bước gradient trên L(θ), dừng sớm khi κ̂(θ) > δ
17. return A
```

**Hai chế độ:**
- *Offline:* $\pi_\theta$ đông lạnh, chỉ dùng làm toán tử (nhanh, phù hợp so sánh thời gian với SCIP).
- *Online (active search):* tinh chỉnh $\pi_\theta$ trên chính instance trong lúc tiến hóa (dòng 13–16). Chỉ cập nhật các tham số decoder + FiLM để giữ encoder cache.

---

## 7. Cơ sở lý thuyết dựa trên KL

### 7.1 Thiết lập và giả thiết

- **(G1)** Môi trường (simulator Mục 2) **tất định**: với $(I, \lambda)$ cố định, trạng thái kế tiếp là hàm tất định của trạng thái và hành động.
- **(G2)** Episode có độ dài hữu hạn $H \le H_{\max}$ (Mục 2.1).
- **(G3)** Mọi chính sách đang xét là masked softmax với **cùng một mask** phụ thuộc trạng thái, nên có cùng giá trên tập hành động hợp lệ và xác suất dương trên đó.
- **(G4)** Trạng thái chứa toàn bộ lời giải dở dang theo thứ tự đã xây (lộ trình dạng danh sách có thứ tự), nên trạng thái xác định duy nhất lịch sử hành động.

Ký hiệu $P_\pi$ là phân phối quỹ đạo sinh bởi $\pi$: $P_\pi(\tau) = \prod_{t} \pi(a_t \mid s_t)$. Hai mục tiêu bị chặn: $f_1 \in [0, P_{\text{tot}}]$, $f_2 \in [0, E_{\text{ref}}]$.

### Mệnh đề 2 (Phân rã KL theo chuỗi)

Dưới (G1)–(G3):

$$
\text{KL}(P_\pi \,\|\, P_{\pi'}) = \mathbb{E}_{\tau \sim P_\pi}\Bigl[\sum_{t=0}^{H-1} \text{KL}\bigl(\pi(\cdot|s_t)\,\|\,\pi'(\cdot|s_t)\bigr)\Bigr].
$$

*Chứng minh.* Do (G1), $\log \frac{P_\pi(\tau)}{P_{\pi'}(\tau)} = \sum_t \log \frac{\pi(a_t|s_t)}{\pi'(a_t|s_t)}$ (không có số hạng chuyển trạng thái). Lấy kỳ vọng theo $P_\pi$ và dùng tính chất tháp: $\mathbb{E}\bigl[\log \tfrac{\pi(a_t|s_t)}{\pi'(a_t|s_t)} \bigm| s_t\bigr] = \text{KL}(\pi(\cdot|s_t)\|\pi'(\cdot|s_t))$. (G3) bảo đảm mọi số hạng hữu hạn. $\square$

*Ý nghĩa:* đại lượng $\hat\kappa$ trong 5.2 là ước lượng không chệch của KL cấp quỹ đạo — cần **tổng** theo bước chứ không phải trung bình, nếu không bán kính trust-region bị co giãn theo độ dài episode (khác nhau giữa N10 và N100).

### Mệnh đề 3 (Một bán kính KL chặn suy giảm của cả hai mục tiêu)

Nếu $\text{KL}(P_{\pi_{\text{old}}} \| P_{\pi_{\text{new}}}) \le \kappa$ thì

$$
\bigl|\mathbb{E}_{\pi_{\text{new}}}[f_1] - \mathbb{E}_{\pi_{\text{old}}}[f_1]\bigr| \le P_{\text{tot}}\sqrt{\kappa/2}, \qquad
\bigl|\mathbb{E}_{\pi_{\text{new}}}[f_2] - \mathbb{E}_{\pi_{\text{old}}}[f_2]\bigr| \le E_{\text{ref}}\sqrt{\kappa/2},
$$

và với mọi $\lambda$: $|J_\lambda(\pi_{\text{new}}) - J_\lambda(\pi_{\text{old}})| \le R_\lambda \sqrt{\kappa/2}$, trong đó $J_\lambda(\pi) = \mathbb{E}_{\pi}[G_\lambda]$ và $R_\lambda$ là độ rộng miền giá trị của $G_\lambda$.

*Chứng minh.* Với hàm $f$ có miền giá trị trong $[a,b]$: $|\mathbb{E}_P f - \mathbb{E}_Q f| \le (b-a)\,\text{TV}(P,Q)$, và bất đẳng thức Pinsker cho $\text{TV}(P,Q) \le \sqrt{\text{KL}(P\|Q)/2}$. $\square$

*Ý nghĩa:* trong bối cảnh đa mục tiêu, một ràng buộc KL duy nhất kiểm soát đồng thời mức thay đổi kỳ vọng của **mọi** mục tiêu và **mọi** hàm vô hướng hóa, nên cập nhật chính sách từ elite (thường lệch về một vùng của mặt Pareto) không thể làm sụp chất lượng ở vùng khác quá mức $R_\lambda\sqrt{\kappa/2}$.

### Mệnh đề 4 (Bài toán cải thiện có điều chuẩn KL và nghiệm đóng)

Với $\beta > 0$, bài toán trên các phân phối quỹ đạo

$$
\max_{q}\ \mathbb{E}_{q}[G_\lambda] - \beta\, \text{KL}(q \,\|\, P_{\pi_{\text{old}}})
$$

có nghiệm duy nhất $q^*(\tau) \propto P_{\pi_{\text{old}}}(\tau)\exp\bigl(G_\lambda(\tau)/\beta\bigr)$.

*Chứng minh.* Nguyên lý biến phân Gibbs (Donsker–Varadhan): $\mathbb{E}_q[G] - \beta\text{KL}(q\|P) = \beta \log Z - \beta\,\text{KL}(q \| q^*)$ với $Z = \mathbb{E}_P[e^{G/\beta}]$; cực đại khi $\text{KL}(q\|q^*) = 0$. $\square$

*Liên hệ với NSGA-II:* khi $\beta \to 0$, $q^*$ hội tụ về phân phối dồn trên tập quỹ đạo tối ưu theo $G_\lambda$. Nếu thay $G_\lambda$ bằng điểm hạng $-\text{rank}(\tau)$ của non-dominated sorting, giới hạn $\beta \to 0$ là phân phối đều trên front hạng 1 — chính là $q_{\mathcal{E}}$ ở 6.4. Do đó $\mathcal{L}_{\text{elite}}$ có thể diễn giải là phép chiếu KL của chính sách lên giới hạn "nhiệt độ 0" của bài toán cải thiện có điều chuẩn KL trên thứ hạng Pareto. Đây là **diễn giải**, không phải đẳng thức: các elite đến từ toán tử O2–O4 chứ không phải từ $P_{\pi_{\text{old}}}$.

### Định lý 1 (Cải thiện đơn điệu xấp xỉ)

Đặt $q^*$ như Mệnh đề 4 và $\varepsilon = \text{KL}(q^* \,\|\, P_{\pi_{\text{new}}})$ là sai số chiếu (chính sách mới học được xấp xỉ $q^*$ tới mức nào). Khi đó

$$
J_\lambda(\pi_{\text{new}}) \;\ge\; J_\lambda(\pi_{\text{old}}) \;+\; \beta\,\text{KL}(q^* \,\|\, P_{\pi_{\text{old}}}) \;-\; R_\lambda\sqrt{\varepsilon/2}.
$$

*Chứng minh.* Vì $q^*$ là nghiệm tối ưu của Mệnh đề 4 và $q = P_{\pi_{\text{old}}}$ là một ứng viên với $\text{KL} = 0$:
$\mathbb{E}_{q^*}[G_\lambda] - \beta\,\text{KL}(q^*\|P_{\pi_{\text{old}}}) \ge J_\lambda(\pi_{\text{old}})$.
Áp dụng Mệnh đề 3 cho cặp $(q^*, P_{\pi_{\text{new}}})$: $J_\lambda(\pi_{\text{new}}) \ge \mathbb{E}_{q^*}[G_\lambda] - R_\lambda\sqrt{\varepsilon/2}$. Cộng hai bất đẳng thức. $\square$

*Hệ quả:* bảo đảm cải thiện chặt khi $\varepsilon < 2\bigl(\beta\,\text{KL}(q^*\|P_{\pi_{\text{old}}})/R_\lambda\bigr)^2$. Thực hành: $\min_\theta \text{KL}(q^*\|P_{\pi_\theta})$ tương đương MLE có trọng số trên mẫu từ $\pi_{\text{old}}$ với trọng số tự chuẩn hóa $w^{(n)} \propto \exp(G_\lambda(\tau^{(n)})/\beta)$ (giống AWR); theo Mệnh đề 2, mất mát này phân rã thành tổng cross-entropy theo bước.

### Mệnh đề 5 (Xác suất tái sinh vùng elite)

Gọi $q_{\mathcal{E}}$ là phân phối đều trên $M$ quỹ đạo chính tắc của tập elite $\mathcal{E}$. Với mọi chính sách $\pi_\theta$:

$$
P_{\pi_\theta}\bigl(\tau \in \mathcal{E}\bigr) \;\ge\; \exp\bigl(-\text{KL}(q_{\mathcal{E}} \,\|\, P_{\pi_\theta})\bigr).
$$

*Chứng minh.* $\text{KL}(q_{\mathcal{E}}\|P_{\pi_\theta}) = -\log M - \frac{1}{M}\sum_{e}\log P_{\pi_\theta}(e)$. Theo Jensen (log lõm): $\log\bigl(\frac{1}{M}\sum_e P_{\pi_\theta}(e)\bigr) \ge \frac{1}{M}\sum_e \log P_{\pi_\theta}(e) = -\log M - \text{KL}$. Suy ra $\sum_e P_{\pi_\theta}(e) \ge e^{-\text{KL}}$. $\square$

*Ý nghĩa:* $\mathcal{L}_{\text{elite}}$ (sai khác hằng số với $\text{KL}(q_{\mathcal{E}}\|P_{\pi_\theta})$) điều khiển trực tiếp tần suất toán tử O1 sinh lại đúng các lời giải elite — chính sách đóng vai trò "bộ nhớ có tham số" của mặt Pareto. Vì nhiều quỹ đạo có thể cho cùng một lời giải, xác suất sinh lại **lời giải** elite còn lớn hơn hoặc bằng chặn này. Mệnh đề 3 và 5 tạo thành hai lực ngược chiều được cân bằng bởi $\alpha$ và $\delta$: bám elite (5) nhưng không rời quá xa chính sách cũ (3).

### Mệnh đề 6 (Tính đơn điệu của archive)

Với archive không giới hạn $\mathcal{A}_g = \text{ND}(\mathcal{A}_{g-1} \cup O_g)$, siêu thể tích $\text{HV}(\mathcal{A}_g)$ (với điểm tham chiếu cố định, ví dụ $(\hat f_1, \hat f_2) = (1+\epsilon, 1+\epsilon)$) không giảm theo $g$.

*Chứng minh.* Thêm điểm không làm giảm HV; bỏ một điểm bị trội (yếu) không làm đổi HV vì vùng nó trội là tập con của vùng mà điểm trội nó trội. $\square$

*Lưu ý:* quần thể NSGA-II kích thước cố định (cắt bằng crowding distance) **không** có tính chất này — vì vậy thuật toán giữ archive không giới hạn riêng (khả thi vì mặt Pareto có không quá $P_{\text{tot}}+1$ điểm, xem Mục 4).

## 8. Đánh giá thực nghiệm

###  Mặt Pareto tham chiếu (instance nhỏ)

Vì $f_1$ nguyên, mặt Pareto chính xác có thể liệt kê bằng ε-constraint lặp với SCIP:

```
v ← +∞
lặp:
    giải  max f1  s.t. f1 ≤ v − 1 (bỏ ở vòng đầu)     → f1*
    giải  min f2  s.t. f1 ≥ f1*                        → f2*  ; thêm (f1*, f2*) vào front
    v ← f1*
cho tới khi f1* = 0
```

### Chỉ số

| Chỉ số | Ghi chú |
|---|---|
| HV | trên $(\hat f_1, \hat f_2)$, điểm tham chiếu $(1.1, 1.1)$ |
| IGD / IGD+ | so với front tham chiếu 8.2 |
| Gap $f_1$ | tại $\lambda = (1, 0)$ so với tối ưu SCIP (`result/f1/...`) |
| Số điểm Pareto tìm được / số điểm thật | |
| Thời gian chạy | so với SCIP (giới hạn 36000s mặc định) |
| Tỉ lệ episode không khả thi (Pha A) | |


###  So sánh và loại bỏ thành phần

**Baseline:** SCIP ε-constraint (instance nhỏ); NSGA-II thuần (chỉ O3, O4, khởi tạo ngẫu nhiên); chính sách thuần (chỉ O1, không tiến hóa); PMOCO/POMO-style không NSGA-II.

**Ablation:**

1. bỏ ràng buộc KL trust-region ($\beta_{\text{KL}} = 0$);
2. bỏ $\mathcal{L}_{\text{elite}}$ ($\alpha = 0$);
3. KL trung bình theo bước thay cho tổng theo bước (kiểm chứng Mệnh đề 2);
4. Tchebycheff ↔ tổng có trọng số;
5. bỏ bias cạnh trong encoder;
6. bỏ khóa động $\xi_v$;
7. giải mã hai pha ↔ xen kẽ (chọn nút đường bộ rồi lấp sortie ngay, không biết $\sigma_k$ chính xác);
8. bỏ tăng cường $D_4$.

---

## 9. Siêu tham số đề xuất

| Nhóm | Tham số | Giá trị |
|---|---|---|
| Pre-train | optimizer | Adam, lr $10^{-4}$, weight decay $10^{-6}$ |
| | batch | 64 instance × 4 $\lambda$ × $N = 64$ quỹ đạo |
| | PPO clip $\epsilon$ | 0.2 |
| | $\kappa_{\text{target}}$ (KL quỹ đạo) | 0.05–0.2 |
| | entropy $c_H$ | 0.01 → 0 (giảm tuyến tính) |
| NSGA-II | $N_{\text{pop}}$ | 100 |
| | $G$ | 200 |
| | $\rho$ (O2) | 0.2–0.4 |
| | chu kỳ cập nhật $U$ | 10 thế hệ |
| | $\alpha$ (elite) | 0.5 |
| | $\delta$ | bằng $\kappa_{\text{target}}$ |
| | $|\Lambda|$ | 101 |

Cấu trúc file:

- train.py: Quản lý vòng lặp huấn luyện chính sách độc lập (pre-training). File này cài đặt thuật toán Policy Gradient với baseline chia sẻ (POMO) trên nhiều quỹ đạo, đồng thời tính toán hàm mất mát chứa ràng buộc KL cấp quỹ đạo.   

- nsga2_kl_rl.py: Chứa vòng lặp thuật toán tổng thể tích hợp RL vào NSGA-II. File này quản lý quá trình khởi tạo quần thể, lưu trữ archive không bị trội, tính khoảng cách crowding, và thực hiện chưng cất/cập nhật mạng online từ các tập elite.   

- operators.py: Cài đặt các toán tử biến đổi cá thể trong NSGA-II. 

- utils.py