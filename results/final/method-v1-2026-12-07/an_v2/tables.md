# Finals analysis: fin_lora + fin_real

Primary: **obj_act_rb_min** = obj_act_rb / 60: etd_act_rb + V_MISS (1 - pos_act_T) + c_loss lost + c_fd FD (blank missions, simulator-truth POS curve); minutes, lower is better. Paired differences are arm1 − arm2 over seed-matched missions (across regimes too: a seed is the same site, subject and conditions), 95 % seed-level bootstrap CIs (10000 resamples); forest CI = cluster bootstrap (forests, then seeds within). Complete seed blocks of 12 only; failed-rerun errors imputed with the arm's worst value: True. Method arm: rule_r. O1 equivalence margin δ = 5 min.

## Batches (planned vs analysed seeds, complete blocks)

| batch | kind | planned seeds | analysed seeds | blocks complete / all | planned jobs | missing jobs | pending errors | failed rerun (worst score) |
|---|---|---|---|---|---|---|---|---|
| fin_lora | blank | 48 | 0 | 0 / 4 | 864 | 111 | 0 | 0 |
| fin_real | real | 36 | 0 | 0 / 3 | 468 | 28 | 0 | 0 |
