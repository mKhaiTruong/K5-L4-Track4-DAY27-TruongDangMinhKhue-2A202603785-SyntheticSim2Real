"""Các phiên bản recipe để so sánh trên stretch/bench_recipe.py (bản thắng được chép vào starter/mixing.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.model import train_detector_head  # noqa: E402
from starter import curation, label_trust, sim_adapt  # noqa: E402
from starter.mixing import build_v2_recipe as v_current, make_same_budget_mix  # noqa: E402,F401

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
THS = np.round(np.arange(0.20, 0.801, 0.025), 3)


def f1(y, p):
    tp = np.sum((y == 1) & (p == 1)); fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0


def ece(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1]))
        if m.sum():
            e += m.sum() / len(y) * abs(y[m].mean() - p[m].mean())
    return float(e)


def proxy(y, sl, p, th, base_dc, margin=0.0):
    """Đúng công thức chấm (có thêm biên an toàn `margin` cho F1 ban ngày)."""
    dc, nr = sl == 0, sl == 3
    nr_s = np.clip((f1(y[nr], (p[nr] >= th).astype(int)) - 0.55) / 0.38, 0, 1)
    dc_pen = max(0.0, (base_dc - 0.025 + margin) - f1(y[dc], (p[dc] >= th).astype(int))) * 12
    return float(nr_s - dc_pen - max(0.0, ece(y.astype(float), p) - 0.06) * 5)


def curated_pool(gen_pack, sim_embs, sim_labels, real_val_X, real_unl, dr_seed=12):
    tk, _ = label_trust.filter_label_trust(gen_pack)
    gk, _ = curation.dedup_and_decontaminate(gen_pack["emb"], tk, real_val_X)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    gs = sim_adapt.estimate_real_gap(csX, real_unl)
    sdr = sim_adapt.apply_targeted_dr(csX, gs, seed=dr_seed)
    return np.vstack([gen_pack["emb"][gk], sdr]), np.concatenate([gen_pack["label"][gk], csy])


def v1_joint(Xtr, ytr, sltr, Xva, yva, slva, unl, G, sX, sy):
    """V1: chọn (alpha, threshold) cùng lúc bằng proxy đúng thang chấm trên val."""
    cX, cy = curated_pool(G, sX, sy, Xva, unl)
    base = train_detector_head(Xtr, ytr).predict_proba(Xva)
    base_dc = f1(yva[slva == 0], (base[slva == 0] >= 0.5).astype(int))
    best = None
    for a in ALPHAS:
        h = train_detector_head(*make_same_budget_mix(Xtr, ytr, cX, cy, a))
        p = h.predict_proba(Xva)
        for th in THS:
            s = proxy(yva, slva, p, th, base_dc, margin=0.01) - 1e-3 * abs(th - 0.5)
            if best is None or s > best[0] + 1e-12:
                best = (s, h, th)
    _, h, th = best
    return {"w": h.w, "b": h.b, "threshold": float(th)}


ALL = ["v_current", "v1_joint"]


def pseudo_scenes(X, y, sl, k=5):
    """Khôi phục nhóm cảnh trong val (không có scene_id): mutual-kNN trên phần dư sau khi trừ mean (slice, label)."""
    X = np.asarray(X, float); Z = X.copy()
    for s in np.unique(sl):
        for c in np.unique(y):
            g = (sl == s) & (y == c)
            if g.any():
                Z[g] -= X[g].mean(0)
    S = curation.cosine_sim_matrix(Z, Z)
    S = np.where((sl[:, None] == sl[None, :]) & (y[:, None] == y[None, :]), S, -9.0)
    np.fill_diagonal(S, -9.0)
    kk = min(k, max(1, len(X) - 1))
    nn = np.argsort(-S, axis=1)[:, :kk]
    A = np.zeros(S.shape, bool)
    A[np.repeat(np.arange(len(X)), kk), nn.ravel()] = True
    A &= A.T
    A &= S > -9.0
    lab = -np.ones(len(X), int); c = 0
    for i in range(len(X)):
        if lab[i] >= 0:
            continue
        st = [i]; lab[i] = c
        while st:
            j = st.pop()
            for q in np.flatnonzero(A[j] & (lab < 0)):
                lab[q] = c; st.append(q)
        c += 1
    return lab


def group_folds(groups, sl, n_folds=5, seed=0):
    """Gán nhóm vào fold, phân tầng theo slice (mỗi slice rải đều qua các fold)."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(groups), int)
    for s in np.unique(sl):
        gs = np.unique(groups[sl == s]); gs = rng.permutation(gs)
        load = np.zeros(n_folds)
        for g in sorted(gs, key=lambda g: -np.sum(groups == g)):
            f = int(np.argmin(load)); fold[groups == g] = f; load[f] += np.sum(groups == g)
    return fold


def _cv_select(Xtr, ytr, Xva, yva, slva, cX, cy, base_dc, alphas, ths, margin, n_folds=5):
    fold = group_folds(pseudo_scenes(Xva, yva, slva), slva, n_folds)
    best = None
    for a in alphas:
        oof = np.zeros(len(yva))
        for f in range(n_folds):
            te = fold == f
            rX = np.vstack([Xtr, Xva[~te]]); ry = np.concatenate([ytr, yva[~te]])
            oof[te] = train_detector_head(*make_same_budget_mix(rX, ry, cX, cy, a)).predict_proba(Xva[te])
        for th in ths:
            s = proxy(yva, slva, oof, th, base_dc, margin) - 1e-3 * abs(th - 0.5)
            if best is None or s > best[0] + 1e-12:
                best = (s, a, th)
    return best


def v2_cv_trainval(Xtr, ytr, sltr, Xva, yva, slva, unl, G, sX, sy):
    """V2: chọn (alpha, th) bằng grouped-CV trên val, rồi huấn luyện cuối trên train + TOÀN BỘ val thật."""
    cX, cy = curated_pool(G, sX, sy, Xva, unl)
    base = train_detector_head(Xtr, ytr).predict_proba(Xva)
    base_dc = f1(yva[slva == 0], (base[slva == 0] >= 0.5).astype(int))
    _, a, th = _cv_select(Xtr, ytr, Xva, yva, slva, cX, cy, base_dc, ALPHAS, THS, margin=0.01)
    h = train_detector_head(*make_same_budget_mix(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), cX, cy, a))
    return {"w": h.w, "b": h.b, "threshold": float(th)}


ALL = ["v_current", "v1_joint", "v2_cv_trainval"]


def v3_cv_multidr(Xtr, ytr, sltr, Xva, yva, slva, unl, G, sX, sy):
    """V3: như V2 nhưng sim được Targeted-DR với 3 seed khác nhau (đa dạng hoá, cùng ngân sách trọng số)."""
    tk, _ = label_trust.filter_label_trust(G)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, Xva)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(sX, sy)
    gs = sim_adapt.estimate_real_gap(csX, unl)
    sims = [sim_adapt.apply_targeted_dr(csX, gs, seed=s) for s in (12, 13, 14)]
    cX = np.vstack([np.repeat(G["emb"][gk], 3, axis=0)] + sims)
    cy = np.concatenate([np.repeat(G["label"][gk], 3)] + [csy] * 3)
    base = train_detector_head(Xtr, ytr).predict_proba(Xva)
    base_dc = f1(yva[slva == 0], (base[slva == 0] >= 0.5).astype(int))
    _, a, th = _cv_select(Xtr, ytr, Xva, yva, slva, cX, cy, base_dc, ALPHAS, THS, margin=0.01)
    h = train_detector_head(*make_same_budget_mix(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), cX, cy, a))
    return {"w": h.w, "b": h.b, "threshold": float(th)}


ALL = ["v_current", "v1_joint", "v2_cv_trainval", "v3_cv_multidr"]


def v0_pipeline(Xtr, ytr, sltr, Xva, yva, slva, unl, G, sX, sy):
    """V0 (baseline): pipeline chuẩn CP2->CP5 (select_mix_ratio max_day_drop=0.04 + calibrate_decision_threshold)."""
    from starter import audit
    from starter.mixing import calibrate_decision_threshold, select_mix_ratio
    cX, cy = curated_pool(G, sX, sy, Xva, unl)
    rows, heads = [], {}
    for a in ALPHAS:
        h = train_detector_head(*make_same_budget_mix(Xtr, ytr, cX, cy, a)); heads[a] = h
        sm = audit.slice_metrics(yva, h.predict_proba(Xva), slva)
        rows.append({"alpha": a, "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
                     "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
                     "night_rain_recall": sm["per_slice"]["night_rain"]["recall"]})
    h = heads[select_mix_ratio(rows, max_day_drop=0.04)["selected_alpha"]]
    cal = calibrate_decision_threshold(yva, h.predict_proba(Xva), slva, max_day_fpr=0.05)
    return {"w": h.w, "b": h.b, "threshold": float(cal["threshold"])}


ALL = ["v0_pipeline", "v1_joint", "v2_cv_trainval", "v3_cv_multidr", "v_current"]
