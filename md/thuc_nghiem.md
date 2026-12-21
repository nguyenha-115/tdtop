# Kịch bản thực nghiệm: TD-TOP đa mục tiêu (max f1, min f2)

Cập nhật 20/12/2026. Kết quả đã có được trình bày ở [readrl.md](readrl.md) mục 6. Tài liệu này mô tả những gì cần chạy, vì sao cần và chạy thế nào.

## 1. Câu hỏi nghiên cứu

| Câu hỏi | Kịch bản | Ưu tiên |
|---|---|---|
| Q1. Phương pháp đề xuất có cho mặt Pareto tốt hơn các MOEA, ổn định qua nhiều seed không? | E1 | 1 |
| Q2. Mạng PPO đã học đóng góp bao nhiêu, so với các toán tử? | E2 | 1 |
| Q3. Khi các MOEA có cùng thời gian chạy, ưu thế có còn không? | E3 | 1 |
| Q4. Mặt Pareto thu được cách mặt Pareto chính xác bao xa? | E4 | 2 |
| Q5. Phương pháp có mở rộng được tới n = 300–1000 không? | E5 | 2 |
| Q6. Số UAV và dung lượng pin ảnh hưởng thế nào? | E6 | 2 |
| Q7. Các lựa chọn khi huấn luyện PPO có quan trọng không? | E7 | 3 |

Nếu thiếu thời gian, chỉ cần **E1–E3** là đủ cho các kết luận chính. Các thuật toán trong thư mục `baseline/` (GA, LNS, VNS) nằm ngoài phạm vi.

## 2. Hiện trạng

**Đã có**

| Kết quả | Phạm vi | Vị trí |
|---|---|---|
| Đề xuất O1–O5 | như trên | `rl/outputs/compare/ppoA2_o15` |
| Không học (O3, O4) | như trên | `rl/outputs/compare/rl_rand` |
| 6 MOEA | như trên; NSGA-II, NSGA-III, PFG-MOEA có thêm L/N300 | `moo/result` |
| NSGA-II, PFG-MOEA, 5 seed (42–46) | 75 instance; **chỉ còn log**, có mặt Pareto cuối và HV cuối, không có lịch sử HV | `rl/outputs/compare/logs_moo_seeds` |
| MILP (max f1) | 45 instance cỡ S, đều tối ưu | `milp/result/f1` |
| Đề xuất O1–O5 (khởi tạo kiểu moo, `--no-init-net`) và 6 MOEA, **5 seed (42–46)**, 30 instance | L/N100, L/N200 | `rl/outputs/seeds5` (`rl/exp_seeds5.py`; bảng và hình: `rl/compare_o15.py --seeds-dir rl/outputs/seeds5`) |
| Mạng ngẫu nhiên O1–O5 (`rand_o15`), seed 42 | 75 instance | `rl/outputs/compare/rand_o15` (`rl/exp_e2.py`) |
| Checkpoint PPO | vòng 450, val_HV 0,746 | `rl/outputs/ppo/checkpoints/best.pt` |
| Dữ liệu độ nhạy | R = 2–6 (45 file), pin 1900–5100 mAh (36 file), cỡ L/N300 | `data/sens_R`, `data/sens_B` |

Checkpoint hiện tại tái lập đúng mặt Pareto đã lưu của `ppoA2_o15` (đã thử trên `S042_N10_R_R3`). Vì vậy các kết quả seed 42 được **dùng lại**, không cần chạy lại.

**Còn thiếu**

- E1 trên S/N10, S/N20, S/N30 vẫn chỉ có một seed cho phương pháp đề xuất (L/N100 và L/N200 đã đủ 5 seed ở `seeds5`).
- `rand_o15` mới có seed 42; chạy seed 43–46 bằng `python rl/exp_e2.py --seeds 43 44 45 46`.
- Cần kiểm tra `seeds5` (khởi tạo `--no-init-net`) có cùng cấu hình với `ppoA2_o15` (khởi tạo bằng mạng, O1) không trước khi gộp hai nguồn vào một bảng; nếu khác thì ghi rõ là hai biến thể.
- Chưa có lần chạy nào cho MOEA chạy bằng thời gian của phương pháp đề xuất.
- Chưa có mặt Pareto chính xác. MILP mới tối ưu f1.
- Phương pháp đề xuất chưa chạy ở L/N300 trở lên và trên dữ liệu độ nhạy.

## 3. Thiết lập chung

### 3.1 Phương pháp

| Ký hiệu | Cấu hình |
|---|---|
| **Đề xuất (O1–O5)** | `--ops O1 O2 O3 O4 O5` |
| Mạng ngẫu nhiên (O1–O5) | như Đề xuất, thêm `--ckpt none` |
| Không học | `--ckpt none --ops O3 O4` |
| PFG-MOEA, NSGA-II, NSGA-III, MODE, MOEA/D, MOPSO | tham số mặc định trong `moo/config.py` |

Mọi phương pháp dùng quần thể 100 và 100 thế hệ, trừ khi kịch bản giới hạn theo thời gian.


### 3.2 Dữ liệu

- **Test chính**: S/N10, S/N20, S/N30 (1 xe), L/N100 (1 xe), L/N200 (2 xe). Mỗi cỡ 15 instance: seed 42–46 × phân bố C, R, RC.
- **Huấn luyện**: S10–S30, L100, L200, L300, seed ≥ 1000. Do đó N200 và N300 **nằm trong** dải cỡ huấn luyện; chỉ từ N400 trở lên mới là ngoại suy.
- **Chỉnh tham số**: chỉ dùng tập `rl/ppo/data/hold` (36 instance, S/N10–N30 và L/N100). Không chỉnh tham số trên bộ test.

### 3.3 Chỉ số

| Chỉ số | Cách tính |
|---|---|
| **HV** (chính, lớn tốt) | `o1 = 1 − f1/F1_REF`, `o2 = f2/F2_REF`, điểm tham chiếu (1, 1), tính lại từ mặt Pareto đã lưu |
| IGD, C-metric (phụ) | `moo/compare.py`, so với hợp các mặt Pareto trên cùng instance |
| f1_max và f2 tại f1_max | nghiệm thu nhiều thông tin nhất |
| Thời gian | thời gian giải mỗi instance; thời gian huấn luyện báo cáo riêng |
| Lỗi kiểm tra ràng buộc | phải bằng 0 |

HV phụ thuộc mạnh vào phân bố, ví dụ ở L/N100 C cao gấp khoảng ba lần R. Vì vậy mọi bảng chính cần kèm bản tách theo C, R, RC.

### 3.4 Seed và thống kê

- **5 seed thuật toán (42–46)** cho các kịch bản chính. Seed này khác với seed trong tên instance. Chọn 5 thay vì 10 để dùng lại các lần chạy đã có. Ở L/N200, độ lệch chuẩn giữa các seed của PFG-MOEA (0,0003) nhỏ hơn nhiều so với khoảng cách tới phương pháp đề xuất (0,015).
- Với mỗi instance, lấy trung bình HV qua các seed, rồi so sánh cặp trên **15 instance mỗi cỡ**. Không gộp 75 cặp (instance, seed) như các mẫu độc lập.
- Kiểm định Wilcoxon hai phía, α = 0,05, hiệu chỉnh Holm cho các so sánh trong cùng một cỡ.
- Báo cáo trung bình ± độ lệch chuẩn giữa các seed, số thắng/thua/hòa (hòa khi HV lệch dưới 10⁻⁶), và chênh lệch HV trung bình. Không chỉ báo cáo p.

### 3.5 Đo thời gian

Mọi phương pháp trong một bảng thời gian phải chạy trên **cùng máy, cùng số tiến trình song song** (`--workers 4`), mỗi tiến trình một luồng, và không để máy sleep. Ghi lại CPU, RAM và phiên bản thư viện.

## 4. Chuẩn bị

| Mã | Việc cần làm | Cần cho |
|---|---|---|
| P1 | `exp_ppo_nsga2.py` đã có `--time-from`. Còn thiếu ở `rl/exp_moo_seeds.py`: `--time-limit`, `--time-from`, `--max-gen`, `--tag`. `--time-from` lấy thời gian của từng instance từ một cấu hình trong `rl/outputs/compare`; `--tag` tách thư mục kết quả để không bị bỏ qua vì file đã tồn tại. | E3, E5 |
| P2 | **Xong**: `rl/log_to_moo.py` dựng lại file định dạng moo (không có lịch sử HV) từ log NSGA-II, PFG-MOEA seed 42–46, ghi vào `moo/result_seeds`. HV tính lại khớp HV trong log (lệch ≤ 5·10⁻⁶). | E1 |
| P3 | **Xong** (bản E1): `rl/summarize_e1.py` → `rl/outputs/e1/e1_summary.md`, `e1_hv_long.csv`: HV trung bình ± std, hạng, thắng/thua/hòa, Wilcoxon–Holm, theo phân bố. Chưa có phần cho E2–E6. | mọi kịch bản |
| P4 | Thêm `--data-root` vào hai script chạy hàng loạt. | E6 |
| P5 | Thêm chế độ ε-constraint vào `milp/ortool.py`. | E4 |

**Lưu ý phiên bản code.** Log seed 42 của NSGA-II/PFG-MOEA (14/12) cho HV khác `moo/result` (5/12) tới ~0,015 và số thế hệ cũng khác (101 so với 100): `moo/result` do code moo cũ hơn tạo ra. Vì vậy chỉ các seed chạy bằng cùng phiên bản code mới nên gộp vào một bảng. Seed 42 của sáu MOEA ở nhóm S đã được chạy lại bằng code hiện tại (`moo/result_seeds/s42`). E1 dùng một cấu hình đề xuất duy nhất: `rl/outputs/seeds5/ppo_o15` (`--no-init-net`) cho cả S và L, nên không còn lẫn `ppoA2_o15` trong bảng E1.

## 5. Các kịch bản

### E1. So sánh với các MOEA, nhiều seed

**Mục đích.** Khẳng định kết quả chính (hiện mới có một seed) và đo độ ổn định của phương pháp đề xuất.

- **Dữ liệu**: 75 instance của bộ test chính.
- **Phương pháp**: Đề xuất (O1–O5) và sáu MOEA, 100 thế hệ, 5 seed.
- **Cần chạy thêm**: chỉ ở S/N10, S/N20, S/N30: Đề xuất, seed 43–46; NSGA-III, MODE, MOEA/D, MOPSO, seed 43–46; NSGA-II và PFG-MOEA lấy từ log (P2). L/N100 và L/N200 đã đủ trong `rl/outputs/seeds5`, chỉ cần tổng hợp (P3).

```bash
# từ thư mục gốc
for s in 43 44 45 46; do
  python rl/exp_ppo_nsga2.py --new ppoA2_o15=rl/outputs/ppo/checkpoints/best.pt --cfg ppoA2_o15 \
    --subfolders S/N10 S/N20 S/N30 --seed $s --workers 4
done
python rl/exp_moo_seeds.py --algo nsga3 mode moead mopso --seeds 43 44 45 46 \
  --subfolders S/N10 S/N20 S/N30 --workers 4
```

- **Báo cáo**: bảng HV (trung bình ± std) theo cỡ và theo phân bố; bảng thắng/thua/hòa và p sau Holm; hình hội tụ HV theo thế hệ (seed 42); mặt Pareto trên ba instance đại diện.
- **Kết luận được khi**: khác biệt có ý nghĩa sau Holm ở từng cỡ. Nếu một cỡ không đạt, ghi rõ cỡ đó, không gộp các cỡ để có ý nghĩa.

### E2. Đóng góp của từng thành phần

**Mục đích.** Trả lời phần cải thiện đến từ mạng đã học hay từ khung toán tử. Cấu hình "Không học" hiện có thiếu cả O1, O2 và O5, nên không trả lời được câu này.

**E2a. Mạng đã học × mạng ngẫu nhiên** (75 instance, 5 seed)

| | Mạng đã học | Mạng ngẫu nhiên |
|---|---|---|
| **O1–O5** | `ppoA2_o15` (có seed 42) | `rand_o15` (**cần chạy**) |

Hai ô chỉ khác trọng số mạng, nên hiệu giữa chúng chính là đóng góp của mạng.

```bash
# seed 42 đã xong; các seed còn lại (script tự bỏ qua file đã có)
python rl/exp_e2.py --seeds 43 44 45 46
```

Chạy seed 42 trước để biết sớm xu hướng, rồi chạy bốn seed còn lại **dù kết quả thế nào**, vì đây là luận điểm trung tâm của phương pháp.

**E2b. Bỏ từng thành phần** khỏi Đề xuất (O1–O5), trên S/N30 và L/N100 (30 instance), seed 42–44

| Cấu hình | Thay đổi so với Đề xuất |
|---|---|
| −O1 | `--ops O2 O3 O4 O5` |
| −O2, O3 | `--ops O1 O4 O5` |
| −O4 | `--ops O1 O2 O3 O5` |
| −O5 | `--ops O1 O2 O3 O4` |
| −đánh bóng | `--polish 0` |
| −khởi tạo heuristic | `--no-init-heur` |
| −chọn cha theo lưới PFG | `--mating tournament` |

**Lưu ý về thời gian.** Các cấu hình có thời gian mỗi thế hệ khác nhau. Ngoài HV sau 100 thế hệ, cần báo cáo HV **tại thời gian của cấu hình nhanh hơn**, đọc từ lịch sử HV đã lưu.

- **Báo cáo**: bảng 2×2 của E2a theo cỡ; bảng ΔHV và thời gian của E2b; hình xác suất chọn O1–O5 theo thế hệ, lấy từ log.

### E3. Cùng thời gian chạy

**Mục đích.** Phương pháp đề xuất chậm hơn PFG-MOEA 12–19 lần khi chạy cùng số thế hệ. Kết quả hiện có chỉ cho thấy nó thắng khi bị cắt ở thời gian của MOEA. Kịch bản này kiểm tra chiều ngược lại: cho MOEA chạy **bằng thời gian của phương pháp đề xuất**.

- **Dữ liệu**: S/N30, L/N100, L/N200 (45 instance).
- **Phương pháp**: Đề xuất (O1–O5), PFG-MOEA (MOEA mạnh nhất), NSGA-II (cùng khung với đề xuất). 3 seed (42–44).
- **Ngân sách**: với mỗi instance, T là thời gian của Đề xuất (O1–O5) ở E1, seed 42. Đặt số thế hệ rất lớn để thời gian là điều kiện dừng duy nhất.

```bash
# cần P1
python rl/exp_moo_seeds.py --algo pfgmoea nsga2 --seeds 42 43 44 --subfolders S/N30 L/N100 L/N200 \
  --time-from ppoA2_o15 --max-gen 100000 --tag eqtime --workers 4
```

- **Báo cáo**: HV tại 10%, 25%, 50% và 100% của T; hình HV theo thời gian (trục log); thắng/thua/hòa tại T.
- **Ngân sách ngắn**: trình bày cả vùng vài giây ở cỡ nhỏ, nơi MODE và MOEA/D đang tốt hơn vì phương pháp đề xuất mất 3–4 giây để khởi tạo.
- **Cách đọc**: nếu ưu thế giảm mạnh hoặc mất ở 100% T, kết luận chính phải viết là "hội tụ nhanh hơn", không phải "mặt Pareto tốt hơn".

### E4. So với mặt Pareto chính xác ở cỡ nhỏ

**Mục đích.** So sánh f1 lớn nhất với MILP không còn giá trị phân biệt. Ở cả 45 instance cỡ S, nghiệm tối ưu phục vụ hết mọi nút, và cả sáu MOEA lẫn phương pháp đề xuất đều đạt f1 tối ưu. Cần so cả mặt Pareto.

- **Dữ liệu**: S/N10 (15 instance). Mở rộng sang S/N20 nếu thời gian cho phép.
- **Cách tính mặt chính xác** (P5). f1 nguyên nên mặt Pareto hữu hạn:
  1. Đặt ngưỡng v = 0.
  2. Giải min f2 với ràng buộc f1 ≥ v, được năng lượng e. Nếu vô nghiệm thì dừng.
  3. Giải max f1 với ràng buộc f2 ≤ e, được điểm Pareto (v′, e).
  4. Đặt v = v′ + 1 và quay lại bước 2.
- **Khối lượng**: mặt Pareto ở S/N10 có khoảng 31 điểm và mỗi lần giải max f1 mất khoảng 1 giây, nên dự kiến khả thi. Bài toán min f2 có thể khó hơn, cần thử trên một instance trước. S/N20 có khoảng 100 điểm, mỗi lần giải khoảng 10 giây.
- **Báo cáo**: HV / HV chính xác (%), IGD tới mặt chính xác, tỉ lệ điểm chính xác tìm được, cho Đề xuất và sáu MOEA. Nếu có phương pháp nào cho HV **lớn hơn** mặt chính xác thì hai mô hình không khớp, phải tìm nguyên nhân trước khi báo cáo.

### E5. Mở rộng quy mô

**Mục đích.** Kiểm tra ở cỡ lớn hơn, gồm cả cỡ chưa có trong dữ liệu huấn luyện.

- **Dữ liệu**: L/N300 (trong dải huấn luyện), L/N500 và L/N1000 (ngoài dải). Mỗi cỡ 3 instance: seed 42 × C, R, RC.
- **Phương pháp**: Đề xuất (O1–O5), Mạng ngẫu nhiên (O1–O5), PFG-MOEA, NSGA-II. Seed 42.
- **Ngân sách thời gian**: 30 phút (N300), 60 phút (N500), 120 phút (N1000), giống nhau cho mọi phương pháp. Trước khi chạy, đo thời gian khởi tạo của Đề xuất ở N1000; nếu nó chiếm quá 20% ngân sách thì tăng ngân sách.
- **Báo cáo**: HV, f1_max, f2 tại f1_max, số thế hệ đã chạy; hình tỉ lệ HV (Đề xuất / PFG-MOEA) theo n. Ở N300, HV của các MOEA đã khoảng 0,95, nên cần xem thêm IGD và f2 tại f1_max.
- **Giới hạn**: 3 instance mỗi cỡ chỉ cho thấy xu hướng, không đủ để kiểm định. Muốn khẳng định thì tăng lên 15 instance.

### E6. Độ nhạy theo số UAV và dung lượng pin

**Mục đích.** Xem thêm UAV hoặc pin mang lại bao nhiêu, và ưu thế có giữ được khi tham số khác lúc huấn luyện (R = 3, pin 4276 mAh) không.

- **Dữ liệu**: `data/sens_R` (R = 2, 3, 4, 5, 6) và `data/sens_B` (1900, 2850, 4276, 5100 mAh). Mỗi mức 9 instance L/N300. Mức R = 3 / 4276 mAh xuất hiện ở cả hai bộ nên chỉ chạy một lần, còn **72 instance** khác nhau.
- **Phương pháp**: Đề xuất (O1–O5) và PFG-MOEA, seed 42, 25 phút mỗi instance.
- **Báo cáo**:
  - f1_max, f2 tại f1_max và số nút được phục vụ theo từng mức, kèm khoảng tin cậy 95%;
  - mức tăng biên của f1_max: `MG(x_j) = (Ī(x_j) − Ī(x_{j−1})) / Ī(x_{j−1}) × 100%`;
  - mặt Pareto chồng nhau theo R trên một instance;
  - chênh lệch HV giữa hai phương pháp theo từng mức.
- **Lưu ý**: F2_REF phụ thuộc vào pin và số UAV, nên **không so HV giữa các mức**. HV chỉ dùng để so hai phương pháp trong cùng một mức.

### E7. Các lựa chọn khi huấn luyện PPO

**Mục đích.** Chỉ làm nếu E2a cho thấy mạng có đóng góp. Nếu mạng không ảnh hưởng tới kết quả cuối, các biến thể huấn luyện cũng không có ý nghĩa thực tế.

| Biến thể | Tham số thay đổi |
|---|---|
| T0 | cấu hình hiện tại trong `rl/config.yaml` |
| T1 | `--no-insert` |
| T2 | `--baseline gae` |
| T3 | `--sizes S10 S20 S30` (kiểm tra khả năng ngoại suy lên L) |
| T4 | `--mb-mode lambda --cor-beta 1.0` (điều chuẩn xung đột giữa các λ; chỉ xem mạng có tốt hơn không) |

- **Huấn luyện**: 500 vòng, khoảng 2,2 giờ mỗi biến thể theo lần chạy trước, cần GPU. PyTorch trên máy hiện tại chưa nhận GPU. Huấn luyện lại cả T0, vì checkpoint hiện tại không lưu tham số huấn luyện.
- **Luôn truyền `--out` riêng**. Mặc định sẽ ghi đè `best.pt`.

```bash
cd rl && python ppo/train.py --baseline gae --out outputs/ppo/ablation/T2
```

- **Đánh giá**: val_HV và val_UT theo vòng; HV của PPO độc lập (`ppo/solve.py`, không có `--nsga2`); HV của Đề xuất (O1–O5) trên tập hold.

## 6. Khối lượng và thứ tự chạy

Ước tính từ thời gian trung bình đã đo ở seed 42, giả sử 4 tiến trình song song.

| Thứ tự | Việc | Tổng giờ tiến trình | Giờ thực |
|---|---|---|---|
| 1 | P1–P3 | – | – |
| 2 | E2a, seed 42 (hai cấu hình mạng ngẫu nhiên) | ~21 | ~5 |
| 3 | E1: đề xuất, 4 seed | ~56 | ~14 |
| 4 | E1: bốn MOEA, 4 seed | ~16 | ~4 |
| 5 | E3: hai MOEA × 3 seed | ~75 | ~19 |
| 6 | E2a, 4 seed còn lại (ba cấu hình) | ~110 | ~28 |
| 7 | E2b: 7 cấu hình × 3 seed | ≤ 65 | ≤ 16 |
| 8 | E5 | ~42 | ~11 |
| 9 | E6 | ~60 | ~15 |
| 10 | E4 | xác định sau khi thử một instance | |
| 11 | E7: 5 biến thể | ~11 giờ GPU | ~11 |

E2a seed 42 được xếp trước vì rẻ và quyết định cách viết luận điểm về vai trò của PPO.

## 7. Bảng và hình trong báo cáo

| Mục | Nội dung | Nguồn |
|---|---|---|
| Bảng 1 | Tham số bài toán, thuật toán và huấn luyện | `data.md`, §3.1 |
| Bảng 2 | HV trung bình ± std theo cỡ, kèm kết quả kiểm định | E1 |
| Bảng 3 | HV theo phân bố C, R, RC | E1 |
| Bảng 4 | Mạng đã học × mạng ngẫu nhiên | E2a |
| Bảng 5 | Bỏ từng thành phần | E2b |
| Bảng 6 | HV tại 10–100% thời gian | E3 |
| Bảng 7 | So với mặt Pareto chính xác | E4 |
| Hình 1 | Hội tụ HV theo thế hệ và theo thời gian | E1, E3 |
| Hình 2 | Mặt Pareto trên ba instance | E1 |
| Hình 3 | Tỉ lệ HV theo n | E5 |
| Hình 4 | Độ nhạy theo R và pin | E6 |
| Phụ lục | IGD, C-metric, thời gian, huấn luyện PPO | E1, E7 |

## 8. Kiểm tra trước khi đưa số liệu vào báo cáo

- [ ] Đủ số file cho mọi (phương pháp, cỡ, seed); không có lần chạy lỗi.
- [ ] Không có lỗi kiểm tra ràng buộc.
- [ ] Trường `ckpt` đúng: `none` với mạng ngẫu nhiên.
- [ ] HV tính lại từ mặt Pareto khớp với HV ghi trong file.
- [ ] Các bảng thời gian chỉ gồm những lần chạy cùng máy, cùng số tiến trình.
- [ ] Mỗi kết luận nêu rõ là "cùng số thế hệ" hay "cùng thời gian".
