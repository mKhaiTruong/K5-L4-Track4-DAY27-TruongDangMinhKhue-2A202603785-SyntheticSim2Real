"""ST1: chọn (min_iou, min_score) từ 60 mẫu kiểm tay sao cho clean_precision_kept >= 0.98 và giữ nhiều mẫu nhất,
rồi đo NR recall ở CP5 (alpha* theo select_mix_ratio, max_day_drop=0.04) so với ngưỡng cố định (0.60, 0.55)."""
from __future__ import annotations

import numpy as np
from _common import curation, label_trust, load, mixing, sim_targeted, sweep


def cp5_nr(pk, tr, va, keep):
    G = pk.gen
    gk, _ = curation.dedup_and_decontaminate(G["emb"], keep, va[0])
    sX, sy = sim_targeted(pk)
    rows = sweep(tr, va, np.vstack([G["emb"][gk], sX]), np.concatenate([G["label"][gk], sy]))
    sel = mixing.select_mix_ratio(rows, max_day_drop=0.04)
    return sel, int(gk.sum())


def main():
    pk, tr, va = load(); G = pk.gen
    grid = []
    for iou in np.round(np.arange(0.20, 0.901, 0.05), 2):
        for sc in np.round(np.arange(0.20, 0.901, 0.05), 2):
            keep, rep = label_trust.filter_label_trust(G, min_iou=iou, min_score=sc)
            q = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            grid.append((iou, sc, rep["kept"], q["kept_in_audit"], q["clean_precision_kept"]))
    ok = [g for g in grid if g[4] >= 0.98]
    # nhiều mẫu nhất trên tập kiểm tay; hoà -> nhiều mẫu nhất toàn pool -> gần ngưỡng mặc định
    best = max(ok, key=lambda g: (g[3], g[2], -abs(g[0] - 0.60) - abs(g[1] - 0.55)))
    print(f"grid {len(grid)} điểm, {len(ok)} điểm đạt precision>=0.98")
    print(f"tuned: min_iou={best[0]}, min_score={best[1]} -> kept_pool={best[2]}, kept_audit={best[3]}, prec={best[4]:.3f}")
    for name, (iou, sc) in {"fixed (0.60,0.55)": (0.60, 0.55), "tuned": (best[0], best[1])}.items():
        keep, rep = label_trust.filter_label_trust(G, min_iou=iou, min_score=sc)
        sel, n_cur = cp5_nr(pk, tr, va, keep)
        print(f"| {name} | kept trust={rep['kept']} | sau dedup={n_cur} | alpha*={sel['selected_alpha']} | "
              f"NR recall={sel['selected_night_rain_recall']:.3f} | DC F1={sel['selected_day_clear_f1']:.3f} |")


if __name__ == "__main__":
    main()
