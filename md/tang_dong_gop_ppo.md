# Tăng đóng góp của mạng PPO trong PPOPS

Cập nhật 26/12/2026. Tài liệu này ghi lại quá trình chọn mạng. R1 và mạng cũ đã bị xóa khỏi project cùng kết quả của chúng; số liệu dưới đây giữ lại để giải thích vì sao chọn R2.

Hai thước đo đóng góp:
- **(a)** ΔHV giữa PPOPS dùng mạng đã học và PPOPS dùng **mạng ngẫu nhiên cùng kiến trúc**.
- **(b)** Tỉ lệ lời giải trong archive cuối do mạng tạo ra (nhãn O1, O2, O3 hoặc khởi tạo bằng mạng).

## 0. Tóm tắt

**Mạng chính: R2 `best_rep.pt`** (`rl/outputs/ppo/checkpoints/best_rep.pt`, trước đây là `R2_v2_repair/`; đặc trưng v2). Mạng cũ chỉ còn trong git (commit `39dce9d`), R1 đã xóa.

| Mạng | (a) ΔHV so với mạng ngẫu nhiên | Thắng/thua (18 cặp) | (b) Tỉ lệ archive | Con O2 vào archive | val_ENTRY |
|---|---|---|---|---|---|
| Mạng cũ (`checkpoints/best.pt`) | +0,0044 | 17/18 | 9,6% | 4,8% | 0,189 |
| R1 `last.pt` | +0,0074 | 18/18 | 9,3% | 5,8% | 0,225 |
| R1 `best_rep.pt` | +0,0072 | 17/18 | 8,3% | 6,3% | 0,225 |
| R2 `best.pt` | +0,0071 | 18/18 | 12,8% | 6,5% | 0,272 |
| **R2 `best_rep.pt`** | **+0,0078** | **18/18** | **14,3%** | **6,7%** | **0,282** |
| Mạng ngẫu nhiên (v1 / v2) | 0 | – | 1,4% / 1,9% | 0,9% / 1,3% | 0,009 / 0,028 |

R2 `best_rep.pt` với phép phá sortie (`--o2-destroy sortie`), cũng 18 cặp: (a) +0,0091 (18/18), (b) 15,5%, con O2 vào archive 7,8%.

**Kết quả trên toàn bộ bộ test** (75 instance × 5 seed, phép phá mặc định `arc`), thước đo (a): S/N10 +0,0008, S/N20 +0,0014, S/N30 +0,0023, L/N100 +0,0109, L/N200 +0,0039; dương ở cả 5 seed, p (Holm) = 0,0003 ở mọi cỡ. Chi tiết: [bang_ket_qua.md](bang_ket_qua.md) bảng 5.

Các điểm chính (trên 18 cặp dùng để chọn mạng):
- **R2 `best_rep.pt` tốt nhất trên cả hai thước đo.** So với mạng cũ, (a) tăng khoảng 75% và (b) tăng khoảng 50%.
- **R1 tăng (a) nhưng không tăng (b).**
- **Đóng góp tập trung ở instance khó** (L/N100 C và RC), nơi R1/R2 làm khoảng cách với mạng ngẫu nhiên tăng xấp xỉ gấp đôi. S/N30 gần như bão hòa: mọi cấu hình chỉ chênh nhau ≤ 0,003 HV.
- **Ở L/N200, R2 vẫn đóng góp rõ:** (a) +0,0037, thắng 9/9 (mục 6).
- **Vai trò thật của mạng lớn hơn nhiều so với (b)** (mục 7). (b) chỉ đếm nhãn của toán tử cuối cùng. Thực tế 86% archive cuối là hậu duệ của con O1–O3 do mạng tạo, so với 25% khi dùng mạng ngẫu nhiên.

## 1. Thiết lập đánh giá

- PPOPS dùng cấu hình mặc định (pop 100, gen 100, M 100, O1–O5, PFG, polish 0,5) trên 6 instance (S042_N30_{C,R,RC}, L042_N100_{C,R,RC}) × 3 seed (42, 43, 44).
- Seed được đặt cho cả numpy lẫn torch. Với cách này, kết quả lưu trước đây được tái lập chính xác (L042_N100_C, seed 42: HV 0,5837).
- Mạng ngẫu nhiên: `--ckpt none` (torch seed theo seed của lần chạy), cùng kiến trúc với mạng được so (`--rand-feat v2` cho R2).
- "Không dùng mạng": `--ops O4 O5 --no-init-net`. Ở cấu hình mặc định, mạng ngẫu nhiên xấp xỉ không dùng mạng: chênh −0,0013, thắng 9/18.

### HV trung bình 3 seed

| Cấu hình | L100_C | L100_RC | L100_R | S30_C | S30_R | S30_RC |
|---|---|---|---|---|---|---|
| Không dùng mạng | 0,5861 | 0,3608 | 0,1853 | 0,8088 | 0,7807 | 0,7703 |
| Mạng ngẫu nhiên v1 | 0,5827 | 0,3581 | 0,1845 | 0,8088 | 0,7794 | 0,7706 |
| Mạng ngẫu nhiên v2 | 0,5804 | 0,3566 | 0,1849 | 0,8082 | 0,7803 | 0,7706 |
| Mạng cũ | 0,5880 | 0,3734 | 0,1851 | 0,8093 | 0,7821 | 0,7724 |
| R1 `last.pt` | 0,5970 | 0,3838 | 0,1848 | 0,8092 | 0,7817 | 0,7718 |
| R1 `best_rep.pt` | 0,5929 | 0,3852 | 0,1858 | 0,8091 | 0,7822 | 0,7721 |
| R2 `best.pt` | 0,5929 | 0,3823 | 0,1850 | 0,8093 | 0,7822 | 0,7716 |
| R2 `best_rep.pt` | 0,5944 | 0,3849 | 0,1860 | 0,8093 | 0,7819 | 0,7716 |

### Kết quả huấn luyện

| Run | Thời gian | val_HV tốt nhất | val_REP tốt nhất |
|---|---|---|---|
| Mạng cũ | – | 0,7461 | 0,0297 |
| R1 | 1,64 giờ, 300 vòng | 0,7474 (vòng 275) | 0,0289 (vòng 250) |
| R2 | 4,45 giờ, 800 vòng | **0,7590** (vòng 550) | 0,0295 (vòng 750) |

Đo lại trên CPU cho kết quả khớp tuyệt đối với log trên GPU.

**val_REP không phản ánh tác dụng trong PPOPS** (xem mục 4), nên đã được thay bằng `val_ENTRY` (mục 5).

## 2. Các hướng không cần huấn luyện lại (đã đo, 18 cặp)

| Thay đổi | ΔHV PPOPS (mạng cũ) | ΔHV PPOPS (mạng ngẫu nhiên) | Khoảng cách học − ngẫu nhiên |
|---|---|---|---|
| `--guide 0.5` | +0,0026 (15/18) | +0,0021 (13/18) | mạng cũ: 0,0044 → 0,0049; R1: 0,0072 → 0,0058 |
| `--scalar tcheby` | +0,0006 (8/18) | +0,0001 | 0,0044 → 0,0049 |
| `--o2-destroy sortie` | +0,0004 (8/18) | +0,0003 | 0,0044 → 0,0046 |

- `--guide` giúp PPOPS cả khi dùng mạng ngẫu nhiên, nên lợi ích này không đến từ tri thức đã học. Không nên dùng nó làm bằng chứng cho đóng góp của mạng.
- **Phép phá sortie** (O2 chỉ phá các cung có sortie) gần như không đổi HV với mạng cũ. Với R2 `best_rep.pt` nó nhỉnh hơn phép phá arc mặc định, nhưng chưa có ý nghĩa thống kê:
  - HV +0,0015 (thắng 14/18, CI95 [−0,0002; +0,0037]);
  - (a) +0,0091 thay vì +0,0078;
  - (b) 15,5% thay vì 14,3%.
- Thích nghi trực tuyến (`--adapt-every`) không giúp.

## 3. Phát hiện cấu trúc: mạng theo λ chỉ nhắm được điểm supported

Chỉ một phần nhỏ điểm trong archive PPOPS nằm trên bao lồi (điểm supported):

| Cỡ | Tỉ lệ điểm supported |
|---|---|
| S/N30 | 9–14% |
| L/N100 | 3,5–12,6% |
| L/N200 | 4,6–6,1% |

Mạng được huấn luyện bằng tổng có trọng số λ, nên về nguyên tắc chỉ nhắm được các điểm supported. Trong archive cuối, lời giải do mạng tạo nằm ở điểm supported với tỉ lệ 10–26%, so với 3–14% của lời giải do O4/O5 tạo (gấp 2–4 lần). Phần lớn archive (các điểm không supported) chủ yếu đến từ O4 (dư PLS) và O5 (thang Pareto).

Hai hướng tài liệu liên quan:
- **NHDE** (NeurIPS 2023): chỉ ra rằng phân rã λ thuần cho tập Pareto nhỏ, và thêm phần thưởng theo HV, có điều kiện theo mặt Pareto hiện tại.
- **PA-Net**: đưa về bài toán có ràng buộc để tránh tổng có trọng số.

## 4. Rà soát độc lập (mỗi phát hiện có một bước phản biện)

**Đã xác nhận:**
- **val_REP không hợp lệ.** Trên S10 mạng ngẫu nhiên thắng mạng đã học. 6 cha (heuristic + O4) quá yếu so với archive PPOPS, và giao thức khác O2/O3 thật (greedy, không O3, không đột biến lộ trình, không đánh bóng). Proxy bám sát PPOPS cho thấy R1 thực ra tăng số con vào archive.
- **Cha trong episode sửa chữa khác xa PPOPS.** Khoảng cách điểm λ tới archive lớn gấp 5–8 lần; 15–30% cha rỗng.
- **O2 phá đều trên mọi cung.** Khoảng 45% lần phá O2 trong PPOPS (khi không đột biến lộ trình) không lấy đi gì, con trùng cha nên bị loại.
- **Phần thưởng λ gần như không tương quan với việc con vào archive.** 71% con vào được archive có điểm λ kém hơn cha.
- **Tín hiệu học yếu.** 42–63% nhóm sửa chữa có return như nhau (không có gradient), và batch sửa chữa nhỏ vẫn nhận nguyên một bước Adam.

**Đã bị bác hoặc điều chỉnh:**
- Bản sao của cha không nhận advantage cao nhất, và R1 sao chép ít hơn mạng cũ.
- Trừ trung bình khi chuẩn hóa advantage không gây lệch, chỉ thêm chút phương sai.
- Cờ "nút giữ chỗ" theo từng nút vô tác dụng, vì nút bị chặn luôn bị che khỏi attention và logits.

## 5. Thước đo `val_ENTRY`

Code: [rl/ppo/repair.py](../rl/ppo/repair.py). Bật khi train bằng `--val-entry`.

Mỗi instance validation (S30, L100, L200; 3 phân bố × 3 instance; tổng 27) có:
- một archive trưởng thành cố định, dựng không dùng mạng: `heuristic_init(100)` + 10 thế hệ O4/O5;
- 40 spec O2 và 20 spec O3 kiểu PPOPS: cha chọn theo lưới PFG, λ theo `assign_lambda`, ρ ∈ [0,2; 0,4], đột biến lộ trình 0,3. Phép phá của O2 đặt bằng `--entry-destroy`, mặc định sortie.

Mạng giải mã bằng lấy mẫu với seed cố định; con được đánh bóng theo tập chỉ số cố định và loại trùng chữ ký. `val_ENTRY` là tỉ lệ con vào được archive (đúng tiêu chí `Archive.would_enter` mà bộ chọn toán tử dùng).

- **Khớp thứ hạng với PPOPS:** trên 5 mạng đã học, tương quan hạng ≈ 0,7 với cả (a) lẫn (b), và cả hai cùng chọn R2 `best_rep.pt`.
- **Tách rõ mạng đã học** (0,19–0,28) khỏi mạng ngẫu nhiên (0,01–0,03).
- **Checkpoint:** khi train với `--val-entry`, checkpoint tốt nhất theo thước đo này lưu ở `best_entry.pt`.
- **Hạn chế:** archive không chứa lời giải của mạng và chỉ tương đương thế hệ 10. Vì vậy `val_ENTRY` hợp để xếp hạng thô, nhưng có thể thổi phồng mức cải thiện nhỏ.

## 6. R2 ở L/N200 (L042_N200_{C,R,RC} × 3 seed, sortie)

| Mạng | HV TB | (a) so với mạng ngẫu nhiên v2 | (b) | Con O2 / O3 vào archive | Điểm O2 / O3 trong archive cuối |
|---|---|---|---|---|---|
| R2 `best_rep.pt` | 0,9046 | **+0,0037** (9/9, CI95 [+0,0030; +0,0044]) | 8,5% | 17,5% / 16,3% | 19,8 / 31,2 |
| Mạng ngẫu nhiên v2 | 0,9009 | – | 0,5% | 1,1% / 0,5% | – |

## 7. Thước đo dòng dõi trong archive cuối

Thước đo (b) chỉ đếm nhãn của toán tử cuối cùng, nhưng hai toán tử không dùng mạng thường lấy lời giải của mạng làm điểm xuất phát:
- O4 cải tiến lời giải của mạng và gắn nhãn O4 cho các con mới;
- O5 lấy cha, đánh bóng rồi gắn nhãn O5 cho bản đánh bóng ([operators.py](../rl/ppo/operators.py), hàm `o5_pareto_ladder`).

Vì vậy (b) đánh giá thấp vai trò của mạng một cách có hệ thống.

Cách đo: gắn cho mỗi lời giải cờ "có tổ tiên là con O1/O2/O3" và truyền cờ này qua O4/O5 từ cha sang con. Script theo dõi không đổi hành vi PPOPS: HV, archive và nguồn gốc giống hệt lần chạy thường. Script này chưa đưa vào repo.

| Mạng (6 instance × 3 seed, sortie) | (b) theo nhãn | Hậu duệ của con O1–O3 |
|---|---|---|
| R2 `best_rep.pt` | 15,5% | **85,7%** (L100 84,7%, S30 86,7%) |
| Mạng ngẫu nhiên v2 | 1,4% | 24,7% |

- So với mạng ngẫu nhiên, tỉ lệ hậu duệ chênh **+61 điểm %** (thắng 18/18 cặp, CI95 [+50; +72]).
- Mạng là nguồn hạt giống chính của PPOPS; O4/O5 chủ yếu hoàn thiện các hạt giống đó.
- Trong số con của mạng đã vào archive lúc sinh ra, khoảng 20% sống tới archive cuối (O2 21%, O3 19%).
- **Lưu ý khi diễn giải:** đây là thước đo mô tả, không phải phản thực tế. Không có mạng, O4/O5 vẫn tìm được các điểm khác: HV khi không dùng mạng chỉ thấp hơn khoảng 0,008. Nên báo cáo thước đo này kèm (a), như một thước đo bổ sung cho (b).

## 8. Theo giai đoạn của PPOPS (R2 `best_rep.pt`, sortie)

Tỉ lệ con vào archive lúc sinh ra (L100), theo cửa sổ 10 thế hệ:

| Thế hệ | 1–10 | 21–30 | 51–60 | 91–100 |
|---|---|---|---|---|
| O2 (mạng) | 22% | 10% | 4,6% | 2,0% |
| O3 (mạng) | 17% | 5,5% | 2,8% | 4,2% |
| O4 | 47% | 14% | 9,7% | 5,6% |
| O5 | 29% | 15% | 11% | 7,9% |

Mạng yếu nhất ở giai đoạn muộn: từ khoảng thế hệ 50, tỉ lệ con của mạng vào archive thấp hơn O4/O5. Bộ chọn toán tử thích nghi vì thế dồn ngân sách sang O4/O5.

Khoảng cách HV giữa R2 và mạng ngẫu nhiên v2 theo thế hệ:

| Instance | Thế hệ 0 | Thế hệ 10 | Thế hệ 30 | Thế hệ 100 |
|---|---|---|---|---|
| L100 | +0,041 | +0,023 | +0,017 | +0,017 |
| S30 | +0,032 | +0,007 | +0,0025 | +0,0014 |

Ở L100, khoảng cách được tạo ra trong 30 thế hệ đầu rồi giữ nguyên tới cuối. Ở S30 khoảng cách thu hẹp dần, vì mặt Pareto bão hòa.

Nếu muốn tăng thêm đóng góp của mạng, giai đoạn muộn là nơi còn dư địa nhất.

## 9. Ghi chú dùng

- **Tái lập R2:** `cd rl && python ppo/train.py --out outputs/ppo/<tên>`. Mặc định trong `config.yaml` là cấu hình của R2; kết quả lưu vào `outputs/ppo/new` nếu không truyền `--out`.
- **Bật `val_ENTRY` khi train:** thêm `--val-entry`. Có thể chỉnh `--entry-sizes`, `--entry-count`, `--entry-every`, `--entry-destroy` và `--workers`. Cache `val_entry.pkl` được dựng trong thư mục `--out` ở lần chạy đầu, rồi dùng lại nếu tham số và file instance không đổi.
- **PPOPS với R2:** dùng `--ckpt rl/outputs/ppo/checkpoints/best_rep.pt`. Đây là mặc định nên không cần truyền. Mốc mạng ngẫu nhiên là `--ckpt none` (`--rand-feat v2` cũng là mặc định). Có thể thêm `--o2-destroy sortie`.
