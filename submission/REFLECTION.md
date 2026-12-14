# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (Claude Opus 5.5).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): AI hỗ trợ cài các hàm trong `starter/` theo docstring/hợp đồng, tìm và sửa B1–B4, dựng bench `stretch/bench_recipe.py` để so sánh các phiên bản `build_v2_recipe`, viết script ST1/ST2 và soạn nháp báo cáo từ các tệp JSON trong `results/`. 5 dự đoán ở mục 1 của REPORT được viết **trước** khi chạy `run.py all`. Mình đã đọc lại toàn bộ mã và số liệu, và chịu trách nhiệm giải thích từng dòng.

## 2. Kiểm chứng độc lập

- **Test công khai + evaluate:** `python run.py test` cho 25/25 pass, `python evaluate.py` cho 70/70 trên P1/P2.
- **Phát hiện bằng số đo, không phải bằng cảm giác:** lần đầu, recipe theo đúng pipeline chuẩn (lọc → DR → `select_mix_ratio` → `calibrate_decision_threshold`) đạt 14.4/15 trên preview, nhìn có vẻ "đủ tốt". Bench 11 kịch bản khắc nghiệt (gói B khác seed làm hidden test) cho thấy nó chỉ đạt 82.7 % trung bình, và tệ nhất 39.3 % ở kịch bản lệch lớp. Nguyên nhân là ngưỡng bị đẩy lên 0.75 làm DC F1 tụt. Số liệu trên dữ liệu MSHV của mình cũng xác nhận điều này: ngưỡng 0.80 làm DC F1 rơi 0.940 → 0.906.
- **Một giả định sai được bắt bằng kiểm tra:** ý tưởng đầu tiên để khôi phục cảnh trong val là gom cụm single-linkage theo cosine. Khi đo bằng `scene_id` thật (chỉ dùng để kiểm chứng, recipe không truy cập), cách này tạo một cụm 180 khung (toàn bộ day_clear dương), tức CV sẽ vô nghĩa. Đã đổi sang mutual-kNN trên phần dư: chỉ xẻ ~5/102 cảnh.
- **Dự đoán sai:** dự đoán 2 (trộn bừa gen_pool sẽ làm NR recall tăng nhẹ) **sai chiều**. Đo được NR recall giảm 0.60 → 0.45 vì ~30 % nhãn bị lật có hệ thống.
- **ST1 cho kết quả "không cải thiện":** báo cáo trung thực là Δ = 0 và giải thích vì sao (plateau, tập kiểm tay không có ca khó), thay vì chọn một điểm lưới nào đó để trông như có cải thiện.
