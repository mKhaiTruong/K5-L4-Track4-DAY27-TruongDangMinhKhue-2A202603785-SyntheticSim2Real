"""Xuất dữ liệu (đã chiếu 32 chiều -> 2D) cho trang trực quan stretch/viz/index.html."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import curation, label_trust, sim_adapt  # noqa: E402

pk = load_pack(LAB / "data" / "my_data"); R, G, S = pk.real, pk.gen, pk.sim
hv = R["honest_val_mask"].astype(bool)
nr = hv & (R["slice_id"] == 3)
Xr, yr = R["emb"][nr].astype(float), R["label"][nr]
U = R["unlabeled_night_rain_emb"].astype(float)

# trục x = hướng phân biệt lớp trên đêm mưa thật; trục y = PC1 phần còn lại
w = train_detector_head(Xr, yr).w; ex = w / np.linalg.norm(w)
ref = np.vstack([Xr, U]); mu = ref.mean(0)
res = (ref - mu) - np.outer((ref - mu) @ ex, ex)
ey = np.linalg.svd(res, full_matrices=False)[2][0]
proj = lambda X: np.round(np.column_stack([(X - mu) @ ex, (X - mu) @ ey]), 3).tolist()

csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"])
gs = sim_adapt.estimate_real_gap(csX, U)
tgt = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
wide = sim_adapt.apply_targeted_dr(csX, {**gs, "dropout_p": 0.78}, seed=12, jitter_range=3.4)

tk, rep = label_trust.filter_label_trust(G)
gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, R["emb"][hv])
fate = np.where(gk, 0, np.where(tk, 2, 1))  # 0 giữ, 1 ảo giác, 2 trùng/rò rỉ

res_dir = LAB / "results"
data = {
    "real": {"xy": proj(Xr), "y": yr.tolist()},
    "unl": proj(U),
    "sim": {"y": csy.tolist(), "raw": proj(csX), "wide": proj(wide), "tgt": proj(tgt)},
    "gen": {"xy": proj(G["emb"].astype(float)), "y": G["label"].tolist(), "fate": fate.tolist()},
    "cp1": json.loads((res_dir / "cp1_audit.json").read_text(encoding="utf-8")),
    "cp3": json.loads((res_dir / "cp3_curation.json").read_text(encoding="utf-8"))["funnel"],
    "cp4": json.loads((res_dir / "cp4_sim_adapt.json").read_text(encoding="utf-8")),
    "cp5": json.loads((res_dir / "cp5_mixing.json").read_text(encoding="utf-8")),
}
for k in ("honest_split_metrics", "leaky_split_metrics"):
    data["cp1"][k] = {s: v["recall"] for s, v in data["cp1"][k]["per_slice"].items()}
out = LAB / "stretch" / "viz" / "data.json"
out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
print(out, out.stat().st_size, "bytes")
for k in ("raw", "wide", "tgt"):
    a = np.array(data["sim"][k]); print(k, a.min(0), a.max(0))
print("real", np.array(data["real"]["xy"]).min(0), np.array(data["real"]["xy"]).max(0))
