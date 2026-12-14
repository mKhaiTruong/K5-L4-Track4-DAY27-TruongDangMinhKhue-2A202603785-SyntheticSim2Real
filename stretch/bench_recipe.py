"""Bench tự dựng cho thử thách mở `build_v2_recipe` (mô phỏng gói Release E1–E5).

Ý tưởng: `data/generate.py` nhận `variant` tuỳ ý -> tự sinh kịch bản khắc nghiệt hơn gói mẫu.
Mỗi kịch bản sinh 2 gói cùng variant, khác seed: gói A đưa cho recipe, gói B làm hidden test
(toàn bộ tập val thật của B, có thể bị lệch lớp đêm mưa). Chấm đúng công thức của `evaluate.py`.

    python stretch/bench_recipe.py [tên_recipe ...]   # mặc định: mọi recipe trong stretch/recipes.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "data"))
sys.path.insert(0, str(LAB / "stretch"))

import generate  # noqa: E402
from lib.io import load_pack  # noqa: E402
from lib.model import DetectorHead, train_detector_head  # noqa: E402

import os
SEED_OFF = int(os.environ.get("BENCH_SEED", "0"))
NORMAL = generate.variant_from_seed(1)


def V(**kw):
    return {**NORMAL, **kw}


# (tên, variant, tỷ lệ dương trong test đêm mưa (None = giữ nguyên 50 %))
SCENARIOS = [
    ("normal_a", generate.variant_from_seed(11), None),
    ("normal_b", generate.variant_from_seed(22), None),
    ("halluc_50", V(halluc_rate=0.50), None),
    ("halluc_62", V(halluc_rate=0.62, dup_rate=0.30), None),
    ("dropout_40", V(dropout_p=0.40), None),
    ("sim_broken", V(sim_exaggerate=6.5, sim_offset=2.6), None),
    ("rain_shift_hi", V(rain_shift=1.4, dropout_p=0.33), None),
    ("leak_dup_hi", V(dup_rate=0.40, leak_count=45), None),
    ("imbal_nr_pos20", V(halluc_rate=0.42), 0.20),
    ("imbal_nr_pos80", V(dropout_p=0.34), 0.80),
    ("all_harsh", V(halluc_rate=0.55, dropout_p=0.36, sim_exaggerate=5.8, sim_offset=2.3, dup_rate=0.32), None),
]


def _f1(y, p):
    tp = int(np.sum((y == 1) & (p == 1))); fp = int(np.sum((y == 0) & (p == 1))); fn = int(np.sum((y == 1) & (p == 0)))
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def _ece(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1]))
        if m.sum():
            e += m.sum() / len(y) * abs(y[m].mean() - p[m].mean())
    return float(e)


def _imbalance(T, pos_frac, rng):
    """Giữ toàn bộ lát khác, lấy mẫu lại lát đêm mưa (theo cảnh) để tỷ lệ dương = pos_frac."""
    sl, y, sc = T["slice_id"], T["label"], T["scene_id"]
    nr = sl == 3
    pos_sc = np.unique(sc[nr & (y == 1)]); neg_sc = np.unique(sc[nr & (y == 0)])
    n_total = min(len(pos_sc), len(neg_sc)) * 2
    k_pos = max(1, int(round(n_total * pos_frac))); k_neg = max(1, n_total - k_pos)
    k_pos = min(k_pos, len(pos_sc)); k_neg = min(k_neg, len(neg_sc))
    keep_sc = np.concatenate([rng.choice(pos_sc, k_pos, replace=False), rng.choice(neg_sc, k_neg, replace=False)])
    keep = (~nr) | np.isin(sc, keep_sc)
    return {k: v[keep] for k, v in T.items()}


def build_scenarios(tmp: Path):
    out = []
    for i, (name, var, pos_frac) in enumerate(SCENARIOS):
        da, db = tmp / f"{name}_A", tmp / f"{name}_B"
        generate.generate(da, var, 1000 + i + SEED_OFF, "BENCH")
        generate.generate(db, var, 5000 + i + SEED_OFF, "BENCH")
        A, B = load_pack(da), load_pack(db)
        hv = B.real["honest_val_mask"].astype(bool)
        T = {k: B.real[k][hv] for k in ("emb", "label", "slice_id", "scene_id")}
        if pos_frac is not None:
            T = _imbalance(T, pos_frac, np.random.default_rng(i))
        out.append((name, A, T))
    return out


def score(recipe, A, T):
    R, G, S = A.real, A.gen, A.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr, sl_tr = R["emb"][~hv], R["label"][~hv], R["slice_id"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]
    out = recipe(X_tr, y_tr, sl_tr, X_va, y_va, sl_va, R["unlabeled_night_rain_emb"], G, S["emb"], S["label"])
    head = DetectorHead(w=np.asarray(out["w"], float).ravel(), b=float(out["b"]))
    th = float(out["threshold"])
    Xt, yt, st = T["emb"], T["label"], T["slice_id"]
    p_base = train_detector_head(X_tr, y_tr).predict_proba(Xt)
    p = head.predict_proba(Xt)
    dc, nr = st == 0, st == 3
    base_dc = _f1(yt[dc], (p_base[dc] >= 0.5).astype(int))
    dc_f1 = _f1(yt[dc], (p[dc] >= th).astype(int))
    nr_f1 = _f1(yt[nr], (p[nr] >= th).astype(int))
    ece = _ece(yt.astype(float), p)
    nr_s = float(np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0, 1))
    frac = float(np.clip(nr_s - max(0.0, (base_dc - 0.025) - dc_f1) * 12 - max(0.0, ece - 0.06) * 5, 0, 1))
    return frac, nr_f1, dc_f1, base_dc, ece, th


def main(names):
    import recipes
    cands = names or recipes.ALL
    with tempfile.TemporaryDirectory() as tmp:
        scen = build_scenarios(Path(tmp))
        summary = {}
        for cname in cands:
            fn = getattr(recipes, cname)
            fr = []
            print(f"\n=== {cname} ===")
            for name, A, T in scen:
                f, nr, dc, bdc, ece, th = score(fn, A, T)
                fr.append(f)
                print(f"  {name:15s} score={f*100:5.1f}%  NR_F1={nr:.3f}  DC_F1={dc:.3f} (base {bdc:.3f})  ECE={ece:.3f}  th={th:.2f}")
            summary[cname] = (float(np.mean(fr)), float(np.min(fr)))
        print("\n| recipe | mean score | worst scenario |\n|---|---|---|")
        for k, (m, w) in summary.items():
            print(f"| {k} | {m*100:.1f}% | {w*100:.1f}% |")


if __name__ == "__main__":
    main(sys.argv[1:])
