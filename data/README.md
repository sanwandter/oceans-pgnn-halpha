# Data

All H&alpha; profiles are continuum-normalized and sampled on the same 200-pixel grid, 6542.8–6582.8 Å.

| File | Content | Shape / fields |
|---|---|---|
| `isosceles_halpha.npy` | ISOSCELES synthetic profiles (training, validation and test) | `(33444, 200)` float |
| `isosceles_labels.csv` | ISOSCELES model parameters, one row per profile, same order | the code uses `TEFF`, `LOGG`, `LOGMDOT`, `RADIUS` |
| `iacob_halpha.npy` | IACOB O-type stars with literature parameters | structured array, 522 stars; the code uses `H_alpha` (200), `Teff`, `logg`, `R`, `source`, `star_name` |
| `uvespop_o_halpha.npy` | UVES POP O-type stars (unlabeled) | `(12, 200)` float |
| `uvespop_o_names.npy` | names of the UVES POP stars, same order | `(12,)` str |
| `min_max_scaler.json` | min and max of each label over the training split, used to normalize labels and denormalize predictions | rewritten by `run.py` with the same values |

ISOSCELES is split 80/10/10 into training, validation and test with a fixed seed (`pgnn/data.py`). IACOB stars are evaluated only inside the validity ranges of the CNO prescription (30,000 ≤ T_eff ≤ 50,000 K, 2.9 ≤ log g ≤ 4.3, 7 ≤ R* ≤ 70 R☉ when R* is known), which leaves 184 stars.
