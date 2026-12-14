# Phần mở rộng · Lab Day 27 (MSHV 2A202603785)

Mã nằm trong `stretch/`. Chạy từ thư mục gốc: `python stretch/<script>.py`. Mọi số liệu dưới đây là của dữ liệu `data/my_data` (MSHV 2A202603785).

## ST1 · Hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay (`stretch/tune_trust.py`)

Quét lưới `min_iou` × `min_score` ∈ [0.20, 0.90] bước 0.05 (225 điểm). Ràng buộc là `clean_precision_kept >= 0.98` trên 60 mẫu kiểm tay; mục tiêu là giữ nhiều mẫu kiểm tay nhất (hoà thì giữ nhiều mẫu toàn pool nhất, rồi chọn điểm gần ngưỡng mặc định nhất).

| Cấu hình | Giữ sau trust | Sau dedup | α* | NR recall | DC F1 |
|---|---|---|---|---|---|
| Cố định (0.60, 0.55) | 451 | 327 | 0.30 | 0.933 | 0.940 |
| Tuned (0.60, 0.55) | 451 | 327 | 0.30 | 0.933 | 0.940 |

**Kết luận:** cả 225/225 điểm lưới đều đạt precision 1.00 và giữ cùng 40 mẫu kiểm tay. Bộ lọc nằm trên một vùng phẳng (plateau) rộng. Nguyên nhân là lỗi ảo giác trong dữ liệu này rất tách biệt: `verifier_score` của mẫu thiếu vật ∈ [0.05, 0.35] còn mẫu sạch ∈ [0.72, 0.98]; hộp lệch dịch 68–135 px nên IoU ≈ 0. Vì vậy NR recall ở CP5 **không đổi** (Δ = 0). Bài học: tập kiểm tay 60 mẫu không đủ để phân biệt các ngưỡng. Muốn tune thật thì cần tập kiểm tay có các ca "khó", tức mẫu lỗi nằm gần biên, ví dụ score 0.5–0.7 hoặc IoU 0.4–0.7.

## ST2 · Hard-Example Curation 50 % (`stretch/hard_mining.py`)

Pool tổng hợp đã làm sạch gồm 734 mẫu (327 gen + 407 sim Targeted DR). Giữ 367 mẫu có `|p_v1 − 0.5|` nhỏ nhất, so với chọn ngẫu nhiên 367 mẫu (trung bình 5 seed), cùng ngân sách trọng số `B = len(real_train)`.

| α | Full 100 % NR / DC F1 | Hard 50 % NR / DC F1 | Random 50 % NR / DC F1 |
|---|---|---|---|
| 0.00 | 0.600 / 0.975 | 0.600 / 0.975 | 0.600 / 0.975 |
| 0.10 | 0.883 / 0.953 | 0.883 / 0.953 | 0.873 / 0.953 |
| 0.20 | 0.917 / 0.951 | 0.917 / 0.951 | 0.923 / 0.951 |
| 0.30 | 0.933 / 0.940 | 0.933 / **0.951** | 0.937 / 0.943 |
| 0.45 | 0.967 / 0.926 | 0.950 / **0.943** | 0.960 / 0.932 |
| 0.65 | 1.000 / 0.906 | 0.983 / 0.921 | 0.990 / 0.904 |
| 0.85 | 1.000 / 0.840 | 1.000 / 0.869 | 1.000 / 0.842 |

**Kết luận:** với một nửa dữ liệu, hard-mining giữ NR recall gần như tương đương. Điểm khác là nó **ít làm hại ban ngày hơn** ở α cao: DC F1 cao hơn +0.011 tại α = 0.45 và +0.027 tại α = 0.85 so với random. Mẫu dễ (p ≈ 0/1) mang thêm phần đặc trưng ngày "lệch" của bộ sinh (kênh 0–6 ngược dấu) mà không thêm thông tin về biên quyết định. Với `select_mix_ratio(max_day_drop=0.04)`, ngưỡng DC F1 ≥ 0.935: hard 50 % cho phép α* = 0.45 với NR = **0.950**, còn random 50 % dừng ở α* = 0.30 với NR = 0.937 và full dừng ở α* = 0.30 với NR = 0.933.

## Thêm · Bench cho thử thách mở `build_v2_recipe` (`stretch/bench_recipe.py`, `stretch/recipes.py`)

**Baseline & metric** (chốt trước khi thử): baseline là pipeline chuẩn CP2→CP5 (`v0_pipeline`). Metric là đúng công thức chấm của `evaluate.py` (NR F1 0.55→0.93, phạt tụt DC F1 so với v1 quá 0.025 ×12, phạt ECE > 0.06 ×5) trên **hidden test**.

**Bench:** `data/generate.py` nhận `variant` tuỳ ý. Mỗi kịch bản sinh 2 gói cùng variant, khác seed: gói A đưa cho recipe, toàn bộ val thật của gói B làm hidden test. Có 11 kịch bản: 2 bình thường, ảo giác 50 %/62 %, dropout 40 %, sim hỏng nặng, rain shift cao, dup/leak cao, lệch lớp NR test (20 %/80 % dương), và một kịch bản gộp tất cả. Chạy 2 bộ seed (`BENCH_SEED=0`, `777`).

| Recipe | Ý tưởng | Mean (seed 0 / 777) | Worst (seed 0 / 777) |
|---|---|---|---|
| `v0_pipeline` | Pipeline chuẩn | 84.9 / 80.4 % | 39.3 / 41.3 % |
| `v1_joint` | Chọn (α, ngưỡng) cùng lúc theo đúng thang chấm, biên an toàn DC 0.01 | 95.2 / 91.7 % | 82.7 / 70.2 % |
| `v2_cv_trainval` | + grouped-CV trên val + huấn luyện cuối trên train+val | 96.3 / 92.4 % | 86.8 / 70.6 % |
| **`v3_cv_multidr`** | + Targeted DR với 3 seed | **95.8 / 95.9 %** | **86.8 / 82.5 %** |

Phát hiện chính:
1. Pipeline chuẩn mất điểm chủ yếu vì **DC F1 tụt**, không phải vì NR. `calibrate_decision_threshold` (FPR ngày ≤ 5 %) đẩy ngưỡng lên 0.70–0.80, recall ban ngày rơi theo, và `max_day_drop=0.04` lỏng hơn mức 0.025 mà thang chấm chịu được. Tối ưu thẳng metric phát hành sửa được phần lớn (+10 điểm mean).
2. Val thật có 120 khung đêm mưa, gấp 10 lần train (12 khung). Dùng nó để huấn luyện cuối là hợp lệ, miễn siêu tham số được chọn bằng CV **theo nhóm cảnh**. Val không có `scene_id`, nên cảnh được khôi phục bằng "pseudo-scene": trừ mean theo (slice, label) → cosine trên phần dư (chủ yếu là nền cảnh) → đồ thị mutual-kNN (k=5) → thành phần liên thông. Cách này chỉ xẻ ~5/102 cảnh, so với single-linkage tạo một cụm khổng lồ 180 khung.
3. DR đa seed làm recipe ổn định hơn trên bộ seed thứ hai (worst 70.6 → 82.5 %).

`v3` được đưa vào `starter/mixing.py::build_v2_recipe`. Preview công khai (P1, P2) đạt 15/15.

## Thêm · Trực quan hoá 2D (`stretch/viz_export.py`, `stretch/viz/index.html`)

Chiếu đặc trưng 32 chiều xuống 2D: trục ngang là hướng phân biệt lớp trên đêm mưa thật, trục dọc là PC1 của phần còn lại. Trang này cho xem sim thô / wide DR / targeted DR so với log thật, các mẫu AI sinh bị lọc, và đường cong trộn α. Mở trực tiếp `stretch/viz/index.html` trong trình duyệt; chạy lại `python stretch/viz_export.py` nếu `results/` thay đổi.
