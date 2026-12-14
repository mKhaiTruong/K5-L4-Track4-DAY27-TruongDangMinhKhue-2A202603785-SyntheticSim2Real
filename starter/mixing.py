"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            # B4: trọng số n_b / N, không lấy trung bình đều qua các bin
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= float(alpha) <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")
    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y).ravel()
    n_r = len(real_y)
    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_r, dtype=float)
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y).ravel()
    n_s = len(synth_y)
    B = float(n_r)
    w = np.concatenate([
        np.full(n_r, (1.0 - alpha) * B / n_r if n_r > 0 else 0.0),
        np.full(n_s, alpha * B / n_s),
    ])
    return np.vstack([real_X, synth_X]), np.concatenate([real_y, synth_y]), w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows rỗng")

    def guard(r):
        return float(r["day_clear_f1"]) if "day_clear_f1" in r else float(r["day_clear_recall"])

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = guard(base)
    base_rec = float(base["day_clear_recall"])
    min_guard = base_guard - max_day_drop

    eligible, rejected = [], []
    for r in sweep_rows:
        ok = (guard(r) + 1e-12 >= min_guard) and (float(r["day_clear_recall"]) + 1e-12 >= base_rec - max_day_drop)
        (eligible if ok else rejected).append(r)
    if not eligible:  # không xảy ra vì baseline luôn hợp lệ, nhưng phòng hờ
        eligible = [base]

    best = None
    for r in sorted(eligible, key=lambda r: float(r["alpha"])):
        if best is None or float(r["night_rain_recall"]) > float(best["night_rain_recall"]) + 1e-9:
            best = r
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": min_guard,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).astype(int).ravel()
    day, night = sl == 0, sl == 3

    rows = []
    for th in np.round(np.linspace(0.15, 0.85, 15), 2):
        pred = (p >= th).astype(int)
        fp = int(np.sum(day & (pred == 1) & (y == 0)))
        tn = int(np.sum(day & (pred == 0) & (y == 0)))
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        yn, pn = y[night], pred[night]
        tp = int(np.sum((yn == 1) & (pn == 1)))
        fpn = int(np.sum((yn == 0) & (pn == 1)))
        fnn = int(np.sum((yn == 1) & (pn == 0)))
        prec = tp / (tp + fpn) if (tp + fpn) > 0 else 0.0
        rec = tp / (tp + fnn) if (tp + fnn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({"threshold": float(th), "night_rain_f1": float(f1),
                     "night_rain_recall": float(rec), "day_clear_fpr": float(fpr)})

    feasible = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if not feasible:
        min_fpr = min(r["day_clear_fpr"] for r in rows)
        feasible = [r for r in rows if r["day_clear_fpr"] <= min_fpr + 1e-12]
    best = None
    for r in feasible:
        if best is None:
            best = r
            continue
        d = r["night_rain_f1"] - best["night_rain_f1"]
        if d > 1e-9 or (abs(d) <= 1e-9 and abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12):
            best = r
    return dict(best)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    # V0 (baseline): đúng pipeline chuẩn CP2 -> CP3 -> CP4 -> quét alpha -> chọn alpha* -> hiệu chuẩn ngưỡng
    from lib.model import train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    trust_keep, _ = label_trust.filter_label_trust(gen_pack)
    gen_keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trust_keep, real_val_X)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    gs = sim_adapt.estimate_real_gap(csX, real_unlabeled_nr)
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
    cur_X = np.vstack([gen_pack["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([gen_pack["label"][gen_keep], csy])

    rows, heads = [], {}
    for a in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
        Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, cur_X, cur_y, a)
        h = train_detector_head(Xm, ym, wm)
        heads[a] = h
        sm = audit.slice_metrics(real_val_y, h.predict_proba(real_val_X), real_val_slices)
        rows.append({"alpha": a,
                     "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
                     "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
                     "night_rain_recall": sm["per_slice"]["night_rain"]["recall"]})
    a_star = select_mix_ratio(rows, max_day_drop=0.04)["selected_alpha"]
    head = heads[a_star]
    cal = calibrate_decision_threshold(real_val_y, head.predict_proba(real_val_X), real_val_slices, max_day_fpr=0.05)
    return {"w": head.w.copy(), "b": float(head.b), "threshold": float(cal["threshold"])}
