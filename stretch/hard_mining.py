"""ST2: hard-mining 50 % (|p_v1 - 0.5| nhỏ nhất) vs chọn ngẫu nhiên 50 % trên kho tổng hợp đã làm sạch,
so sánh đường cong trộn alpha ở cùng ngân sách (trung bình 5 seed cho nhánh ngẫu nhiên)."""
from __future__ import annotations

import numpy as np
from _common import ALPHAS, curation, label_trust, load, sim_targeted, sweep, train_detector_head


def main():
    pk, tr, va = load(); G = pk.gen
    tk, _ = label_trust.filter_label_trust(G)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, va[0])
    sX, sy = sim_targeted(pk)
    cX = np.vstack([G["emb"][gk], sX]); cy = np.concatenate([G["label"][gk], sy])
    p = train_detector_head(*tr).predict_proba(cX)
    k = len(cy) // 2
    hard = np.argsort(np.abs(p - 0.5), kind="stable")[:k]
    curves = {"full_100%": sweep(tr, va, cX, cy), "hard_50%": sweep(tr, va, cX[hard], cy[hard])}
    rnd = [sweep(tr, va, cX[idx], cy[idx]) for idx in
           (np.random.default_rng(s).choice(len(cy), k, replace=False) for s in range(5))]
    curves["random_50%(5 seeds)"] = [{key: float(np.mean([r[i][key] for r in rnd])) for key in rnd[0][i]} for i in range(len(ALPHAS))]
    print(f"pool sạch = {len(cy)} mẫu, giữ {k}; tỷ lệ dương: hard={cy[hard].mean():.2f}, full={cy.mean():.2f}")
    print("| alpha | " + " | ".join(f"{n} NR rec / DC F1" for n in curves) + " |")
    print("|---" * (len(curves) + 1) + "|")
    for i, a in enumerate(ALPHAS):
        print(f"| {a:.2f} | " + " | ".join(f"{c[i]['night_rain_recall']:.3f} / {c[i]['day_clear_f1']:.3f}" for c in curves.values()) + " |")


if __name__ == "__main__":
    main()
