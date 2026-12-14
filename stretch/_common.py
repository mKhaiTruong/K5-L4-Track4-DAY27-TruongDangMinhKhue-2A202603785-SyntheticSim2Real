"""Tiện ích chung cho stretch: dựng lại pipeline CP5 trên dữ liệu MSHV để đo NR recall tại alpha cho trước."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)


def load():
    pk = load_pack(LAB / "data" / "my_data")
    R = pk.real
    hv = R["honest_val_mask"].astype(bool)
    return pk, (R["emb"][~hv], R["label"][~hv]), (R["emb"][hv], R["label"][hv], R["slice_id"][hv])


def sim_targeted(pk):
    S, R = pk.sim, pk.real
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"])
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    return sim_adapt.apply_targeted_dr(csX, gs, seed=12), csy


def sweep(tr, va, cX, cy, alphas=ALPHAS):
    X_tr, y_tr = tr; X_va, y_va, sl_va = va
    rows = []
    for a in alphas:
        h = train_detector_head(*mixing.make_same_budget_mix(X_tr, y_tr, cX, cy, a))
        sm = audit.slice_metrics(y_va, h.predict_proba(X_va), sl_va)
        rows.append({"alpha": a, "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
                     "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
                     "day_clear_f1": sm["per_slice"]["day_clear"]["f1"]})
    return rows
