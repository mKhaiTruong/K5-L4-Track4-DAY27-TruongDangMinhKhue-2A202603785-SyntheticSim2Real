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
    # Công thức V3 (thắng trên bench stretch/bench_recipe.py: 11 kịch bản khắc nghiệt x 2 bộ seed,
    # mean 95.9 % vs 82.7 % của pipeline chuẩn; xem submission/STRETCH.md):
    #   1. Làm sạch gen (label trust + decontam/dedup), sanitize sim, Targeted DR với 3 seed (đa dạng hoá sim).
    #   2. Chọn (alpha, threshold) CÙNG LÚC bằng grouped-CV trên val thật, tối đa đúng thang chấm phát hành
    #      (NR F1, phạt tụt DC F1 có biên an toàn 0.01, phạt ECE). Nhóm = "pseudo-scene" khôi phục bằng mutual-kNN.
    #   3. Huấn luyện cuối trên train + TOÀN BỘ val thật (val có ~10x số khung đêm mưa thật so với train).
    from lib.model import train_detector_head
    from starter import curation, label_trust, sim_adapt

    Xtr = np.asarray(real_train_X, dtype=float); ytr = np.asarray(real_train_y).astype(int).ravel()
    Xva = np.asarray(real_val_X, dtype=float); yva = np.asarray(real_val_y).astype(int).ravel()
    slva = np.asarray(real_val_slices).astype(int).ravel()

    tk, _ = label_trust.filter_label_trust(gen_pack)
    gk, _ = curation.dedup_and_decontaminate(gen_pack["emb"], tk, Xva)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    parts_X, parts_y = [np.repeat(np.asarray(gen_pack["emb"], float)[gk], 3, axis=0)], [np.repeat(gen_pack["label"][gk], 3)]
    if len(csy) > 0:
        gs = sim_adapt.estimate_real_gap(csX, real_unlabeled_nr)
        for s in (12, 13, 14):
            parts_X.append(sim_adapt.apply_targeted_dr(csX, gs, seed=s)); parts_y.append(csy)
    cX = np.vstack(parts_X) if sum(len(y) for y in parts_y) else np.zeros((0, Xtr.shape[1]))
    cy = np.concatenate(parts_y).astype(int)

    p_base = train_detector_head(Xtr, ytr).predict_proba(Xva)
    base_dc = _f1(yva[slva == 0], (p_base[slva == 0] >= 0.5).astype(int))

    n_folds = 5
    fold = _group_folds(_pseudo_scenes(Xva, yva, slva), slva, n_folds)
    ths = np.round(np.arange(0.20, 0.801, 0.025), 3)
    best = None
    for a in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
        oof = np.zeros(len(yva))
        for f in range(n_folds):
            te = fold == f
            if not te.any():
                continue
            rX = np.vstack([Xtr, Xva[~te]]); ry = np.concatenate([ytr, yva[~te]])
            oof[te] = train_detector_head(*make_same_budget_mix(rX, ry, cX, cy, a)).predict_proba(Xva[te])
        for th in ths:
            s = _release_proxy(yva, slva, oof, th, base_dc, margin=0.01) - 1e-3 * abs(th - 0.5)
            if best is None or s > best[0] + 1e-12:
                best = (s, a, float(th))
    _, a_star, th_star = best
    head = train_detector_head(*make_same_budget_mix(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), cX, cy, a_star))
    return {"w": head.w.copy(), "b": float(head.b), "threshold": th_star}


# ---------------- helper cho build_v2_recipe ----------------
def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int(np.sum((y == 1) & (pred == 1))); fp = int(np.sum((y == 0) & (pred == 1))); fn = int(np.sum((y == 1) & (pred == 0)))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0


def _release_proxy(y, sl, p, th, base_dc, margin=0.0) -> float:
    """Thang chấm phát hành: NR F1 (0.55..0.93) - phạt tụt DC F1 (x12, biên an toàn `margin`) - phạt ECE > 0.06 (x5)."""
    dc, nr = sl == 0, sl == 3
    nr_s = float(np.clip((_f1(y[nr], (p[nr] >= th).astype(int)) - 0.55) / 0.38, 0.0, 1.0))
    dc_pen = max(0.0, (base_dc - 0.025 + margin) - _f1(y[dc], (p[dc] >= th).astype(int))) * 12.0
    ece_pen = max(0.0, expected_calibration_error(y, p) - 0.06) * 5.0
    return nr_s - dc_pen - ece_pen


def _pseudo_scenes(X, y, sl, k: int = 5) -> np.ndarray:
    """Khôi phục nhóm cảnh trong val (không có scene_id) để CV không rò rỉ cảnh:
    trừ mean theo (slice, label) -> cosine trên phần dư (nền cảnh) -> đồ thị mutual-kNN -> thành phần liên thông."""
    from starter.curation import cosine_sim_matrix

    X = np.asarray(X, float); Z = X.copy()
    for s in np.unique(sl):
        for c in np.unique(y):
            g = (sl == s) & (y == c)
            if g.any():
                Z[g] -= X[g].mean(axis=0)
    n = len(X)
    if n <= 1:
        return np.zeros(n, int)
    S = cosine_sim_matrix(Z, Z)
    S = np.where((sl[:, None] == sl[None, :]) & (y[:, None] == y[None, :]), S, -9.0)
    np.fill_diagonal(S, -9.0)
    kk = min(k, n - 1)
    nn = np.argsort(-S, axis=1)[:, :kk]
    A = np.zeros(S.shape, bool)
    A[np.repeat(np.arange(n), kk), nn.ravel()] = True
    A &= A.T
    A &= S > -9.0
    lab = -np.ones(n, int); c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]; lab[i] = c
        while stack:
            j = stack.pop()
            for q in np.flatnonzero(A[j] & (lab < 0)):
                lab[q] = c; stack.append(q)
        c += 1
    return lab


def _group_folds(groups, sl, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Gán nhóm vào fold, phân tầng theo slice (cân tải theo số mẫu, nhóm lớn trước)."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(groups), int)
    for s in np.unique(sl):
        gs = rng.permutation(np.unique(groups[sl == s]))
        load = np.zeros(n_folds)
        for g in sorted(gs, key=lambda g: -np.sum(groups == g)):
            f = int(np.argmin(load)); fold[groups == g] = f; load[f] += np.sum(groups == g)
    return fold
