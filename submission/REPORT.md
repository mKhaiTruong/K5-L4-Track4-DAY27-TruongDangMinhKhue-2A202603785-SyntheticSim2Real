# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603785
- **Họ và tên:** Trương Đặng Minh Khuê
- **Lớp (L3/L4):** L4

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng ảo** (thổi phồng, dự kiến +0.15–0.30). Các khung cùng một cảnh gần như trùng nhau, nên khi chia theo khung, model đã "thấy" cảnh đó lúc train → đo khả năng nhớ chứ không phải tổng quát hoá. Ca hiếm ít cảnh nên mỗi cảnh rò rỉ chiếm tỷ trọng lớn → hiệu ứng mạnh nhất ở đêm mưa. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể tăng nhẹ hoặc đứng yên nhưng thấp hơn nhiều so với bản đã lọc, vì nhãn ảo giác (thiếu vật → nhãn 0 cho mẫu dương, vật ma) dạy sai biên quyết định; ban ngày có thể tụt F1/precision do nhiễu nhãn kéo bias. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không.** Lặp lại cùng 24 khung chỉ tăng trọng số, không thêm thông tin mới; ESS Kish sẽ thấp hơn hẳn 360 (dự kiến chỉ vài trăm hoặc ít hơn, bị trần bởi số mẫu thật độc lập) và dễ overfit vào 24 khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu **khớp thống kê** (Targeted DR) tốt hơn. Nhiễu quá rộng (dropout 78 %, ±340 %) phá huỷ tín hiệu phân biệt lớp — model học từ dữ liệu gần như ngẫu nhiên; còn targeted DR đưa sim về đúng thang đo + tỷ lệ rớt tín hiệu của log thật nên dịch chuyển phân phối đúng chỗ. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` / `day_clear_recall` (nhóm bảo vệ ban ngày) và `macro_recall`/các lát cắt cũ như `day_occluded` sẽ tụt; ECE cũng có thể tăng. Recall đêm mưa vẫn có thể cao nên không được nhìn mỗi nó. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0.983**, đêm mưa `night_rain` = **0.600**, `macro_recall` = **0.888**.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0.909**, độ thổi phồng `optimism_gap` = **+0.309**.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Recall `overall` (honest) = 0.908 vì day_clear chiếm 360/612 mẫu val; night_rain chỉ 120 mẫu nên recall 0.60 của nó gần như không kéo được trung bình xuống. Ở bản leaky, `check_scene_leakage` báo 216 cảnh dùng chung và **100 %** khung val (432/432) thuộc cảnh đã thấy lúc train. Mỗi cảnh có 6 khung mang cùng nền cảnh (10 kênh bối cảnh tĩnh), nên model chỉ cần nhớ nền cảnh, không cần học tín hiệu mưa. Night_rain chỉ có 2 cảnh ở train, nên ở bản honest model gần như chưa thấy cảnh mưa nào; khi rò rỉ, mọi cảnh mưa ở val đều "đã gặp", vì vậy recall nhảy 0.60 → 0.91, mức thổi phồng lớn nhất trong 4 lát cắt (day_clear thậm chí giảm 0.983 → 0.944). `group_scene_split(seed=42)` cho 0 cảnh dùng chung.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | 100 % nhãn đêm mưa nhưng ~30 % lỗi ảo giác, ~20 % gần trùng, có mẫu rò rỉ từ val |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | −189 (63 / 63 / 63) → còn 451 (70.5 %) | Precision mẫu sạch trên tập kiểm tay = **1.00** (40 mẫu giữ, dirty rejection recall = 1.00) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | −124 (19 rò rỉ val + 105 trùng) → còn 327 | Nếu giữ 19 mẫu rò rỉ thì val đêm mưa bị thổi phồng giống CP1; 105 bản gần trùng chỉ nhân trọng số của ~20 mẫu gốc (giảm ESS). Ngân sách informative chọn 140/327 |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **215.3** | So với số lượt danh nghĩa = **852** (= 840 khung train thường + 12 khung mưa × 15); 852 mẫu mới độc lập cho ESS = 852 |

Vì sao oversample bị trần ESS: lặp lại một khung 15 lần không thêm thông tin mới mà chỉ dồn trọng số. Kish ESS = (Σw)²/Σw² tụt từ 852 xuống 215, tức gần 3/4 "ngân sách mẫu" là ảo. Ngoài ra 12 khung đó chỉ đến từ 2 cảnh, nên model học thuộc 2 nền cảnh đó. Ở CP5 oversample ×15 đạt NR recall 0.85, nhưng đó là ở ngưỡng 0.5 và không cải thiện độ đa dạng.

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0.238**, khoảng cách chuẩn L2 `mean_l2_gap` = **9.62**. Sanitize loại 9 khung NaN/Inf + 4 khung gai nhiễu (407/420 giữ lại).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json`:

| Cấu hình | NR recall | DC recall | DC F1 | macro recall |
|---|---|---|---|---|
| `real_only` | 0.600 | 0.983 | 0.975 | 0.888 |
| `raw_sim` | **0.483** | **0.533** | **0.606** | 0.715 |
| `wide_dr` (dropout 0.78, jitter 3.4) | 0.750 | 0.978 | 0.970 | 0.907 |
| `targeted_dr` | **0.933** | 0.961 | 0.945 | **0.940** |

  `raw_sim` thất bại vì sim lệch thang đo: các kênh mưa bị phóng đại ~3–4× và dịch tâm, kênh ban ngày bị co 0.35× và dịch theo `W_DAY` (L2 gap 9.6), lại không có dropout. Model học trên sim đặt biên quyết định sai chỗ khi gặp dữ liệu thật, nên kéo sập cả lát ban ngày (DC recall 0.53) chứ không chỉ đêm mưa. `wide_dr` chữa được phần thang đo (vẫn chuẩn hoá về thống kê thật), nhưng dropout 78 % + jitter ±340 % xoá gần hết tín hiệu phân biệt lớp. Sim lúc đó gần như nhiễu có nhãn, chỉ giúp nhẹ (+0.15). `targeted_dr` khớp mean/std kênh đang hoạt động và tỷ lệ rớt 23.8 % của log thật, nên sim nằm đúng phân phối đêm mưa thật mà vẫn giữ tín hiệu: +0.33 recall, đổi lại DC F1 −0.03.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0.30**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, ngưỡng 0.935): **0.45, 0.65, 0.85** (DC F1 = 0.926 / 0.906 / 0.840).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0.80** (FPR ban ngày = **0.033**), sai số hiệu chuẩn `ECE` = **0.035**.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **0.600**, F1 ban ngày = **0.975**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0.450**, F1 ban ngày = **0.758**. Kết quả tệ hơn cả không trộn, vì nhãn ảo giác (thiếu vật gán y=1 cho đặc trưng âm, vật ma gán y=0 cho đặc trưng dương) dạy ngược biên quyết định.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = **0.933** (ngưỡng 0.5), F1 ban ngày = **0.940**. Sau khi hiệu chuẩn ngưỡng 0.80: NR recall 0.85 / NR F1 0.911, nhưng DC F1 tụt còn **0.906** (DC recall 0.856, xem `candidate_v2.json`).
  - Oversample ×15 cùng ngân sách: đêm mưa = 0.850, F1 ban ngày = 0.951.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập này gồm 80 % mẫu sinh, tức cùng phân phối với dữ liệu đã trộn vào train. Đường của nó tăng đơn điệu 0.62 → 0.97 khi α tăng, nên luôn "khuyên" chọn α = 0.85. Trên val thật, α = 0.85 lại làm DC F1 rơi 0.975 → 0.840 và day_occluded recall 1.00 → 0.94. Tập test sinh chỉ đo việc model khớp với chính bộ sinh (có cả nhãn của bộ sinh), không đo hiệu năng ngoài đời, và hoàn toàn mù với lỗi quên nhóm ban ngày. Thước đo phát hành phải là dữ liệu thật, chia theo cảnh, báo theo lát cắt.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - **B1** `audit.optimism_gap` trả `honest − leaky` (sai dấu). Mức thổi phồng +0.31 bị báo thành −0.31, tức leaky trông như *bi quan* hơn, che mất lỗi chia tập.
  - **B2** `label_trust.box_area` không chặn độ rộng/cao âm. Hộp rỗng `[-1,-1,-1,-1]` có diện tích 0 thì đúng, nhưng hộp ngược kiểu `x2<x1, y2<y1` cho (−w)(−h) > 0, nên mẫu "thiếu vật" lọt qua cổng `area <= 0`.
  - **B3** `sim_adapt.channel_mean_std` lấy mean/std của *cả ma trận* thay vì theo từng kênh. Targeted DR khi đó không sửa được lệch thang đo riêng của kênh mưa (×3–4) và kênh ngày (×0.35), sim vẫn lệch như `raw_sim`.
  - **B4** `mixing.expected_calibration_error` lấy trung bình đều qua các bin thay vì trọng số `n_b/N`. Một bin thưa có sai số lớn sẽ thổi phồng ECE (test: 0.23 đúng so với giá trị sai), làm sai quyết định có cần hiệu chuẩn hay không.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all`:
  1. **Đúng.** Gap đo được +0.309 (0.60 → 0.91), nằm trong khoảng dự đoán +0.15–0.30 (hơi vượt cận trên). Cơ chế đúng như dự đoán: 100 % khung val leaky thuộc cảnh đã thấy, và night_rain có ít cảnh train nhất nên bị thổi phồng nhiều nhất.
  2. **Lệch một nửa.** Dự đoán ban ngày tụt là đúng (DC F1 0.975 → 0.758). Nhưng NR recall **không** tăng mà *giảm* 0.60 → 0.45. Mình đánh giá thấp mức độc hại: ~30 % nhãn bị lật có hệ thống (đặc trưng mưa ngược dấu với nhãn) đủ để kéo ngược trọng số kênh mưa, chứ không chỉ "giảm hiệu quả".
  3. **Đúng.** ESS = 215 so với 852 lượt danh nghĩa. Lưu ý dữ liệu của mình chỉ có 12 khung đêm mưa train (không phải 24), nên ×15 là 180 lượt, và phần lặp đó gần như không thêm ESS.
  4. **Đúng.** Targeted DR 0.933 so với wide DR 0.750 (NR recall).
  5. **Đúng.** Ở α = 0.85: DC F1 0.975 → 0.840, DC recall 0.983 → 0.878, day_occluded recall 1.00 → 0.94, ECE 0.025 → 0.045, trong khi NR recall = 1.00 vẫn "đẹp".
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. **Sửa cách chọn ngưỡng.** `calibrate_decision_threshold` (FPR ≤ 5 %) đẩy ngưỡng lên 0.80 làm DC F1 tụt 0.940 → 0.906 (vượt mức cho phép). Phần mở rộng (submission/STRETCH.md) cho thấy chọn (α, ngưỡng) **cùng lúc** theo thang phát hành (NR F1 + phạt tụt DC F1 + ECE) tốt hơn hẳn: bench 11 kịch bản cho 82.7 % → 95.9 %.
  2. Phát lại log (log replay) đêm mưa **mới**, theo cảnh, chưa từng dùng để chọn α/ngưỡng. Val hiện đã bị dùng để chọn siêu tham số nên lạc quan.
  3. Kiểm thử vòng kín: đo tỷ lệ báo động giả ban ngày theo **giờ vận hành** (không chỉ FPR khung), độ ổn định dự đoán qua các khung liên tiếp trong một cảnh, và hành vi khi dropout cảm biến > mức đã ước lượng (35–40 %).
  4. Cổng phát hành: DC F1 không tụt > 2.5 điểm so với v1, NR F1 ≥ ngưỡng mục tiêu, ECE ≤ 0.06, và shadow-mode một thời gian trước khi thay v1.
