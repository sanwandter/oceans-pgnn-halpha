# Physics-Guided Neural Networks for Stellar Parameter Estimation

<p align="center">
  <img src="docs/images/oceans_logo_color.png" alt="OCEANS logo" height="80"/>
  &nbsp;&nbsp;&nbsp;
  <img src="docs/images/EN_FundedbytheEU_RGB_POS.png" alt="Funded by the European Union" height="80"/>
</p>

A physics-guided neural network (PGNN) that estimates T<sub>eff</sub>, log g, log Ṁ and R<sub>*</sub> of O-type stars from their Hα profile. Developed within [OCEANS](https://stel.asu.cas.cz/OCEANS/) (*Overcoming Challenges in the Evolution And Nature of Massive Stars*, Horizon Europe).

A 1D ResNet is trained on the synthetic ISOSCELES grid (33,444 spectra) and regularized with the CNO mass-loss prescription (Figueroa-Tapia et al. 2026) as a physics-consistency loss. No observed labels are used for training; the model is evaluated on real spectra from IACOB (184 stars with literature parameters) and UVES POP (12 stars, unlabeled).

## Key results

Mean normalized MAE over T<sub>eff</sub>, log g and R<sub>*</sub>, 5 seeds:

- The physics loss **halves the error on IACOB** (0.52 → 0.27) at a modest in-distribution cost, and removes physically inconsistent predictions.
- The gain is robust to the physics weight: λ<sub>max</sub> from 0.05 to 0.50 changes it by less than 0.02.
- **GradNorm** matches the IACOB error of the fixed-λ runs with ~33% lower in-distribution error than the best of them.

<p align="center">
  <img src="docs/images/iacob_scatter.png" width="900" alt="Predicted vs literature parameters on IACOB stars, baseline vs PGNN"/>
  <br/>
  <em>Predicted vs literature parameters for IACOB stars (seed 42). Shaded boxes: validity ranges of the CNO prescription.</em>
</p>

<p align="center">
  <img src="docs/images/latent_space.png" width="900" alt="t-SNE of the encoder latent space, baseline vs PGNN"/>
  <br/>
  <em>t-SNE of the encoder latent space (seed 42). With the physics loss, observed spectra move into the region of the synthetic ones.</em>
</p>

## Method

The loss adds to the supervised MSE (mean over the four normalized parameters) a physics term: the predicted log Ṁ is compared with the value the CNO prescription gives for the model's *own* predicted T<sub>eff</sub>, log g and R<sub>*</sub>.

```math
\mathcal{L} = \mathcal{L}_\mathrm{sup} + \lambda(e)\,\frac{\mathcal{L}_\mathrm{phys}}{\mathcal{L}_\mathrm{phys}^\mathrm{ref}},
\qquad
\mathcal{L}_\mathrm{phys} = \mathrm{MSE}\left(\widehat{\log\dot{M}},\ \log\dot{M}_\mathrm{CNO}\right)
```

```math
\log\dot{M}_\mathrm{CNO} = -20.74 + 1.44\,\log_{10} R_* - 3.85\,\log g + 16.81\,\log_{10}\frac{T_\mathrm{eff}}{10^3\,\mathrm{K}}
```

$`\mathcal{L}_\mathrm{phys}^\mathrm{ref}`$ is the residual of the true training labels under the same prescription, so λ is dimensionless. λ(e) ramps linearly from 0 to λ<sub>max</sub>, after a delay when training from scratch, so the supervised fit converges first. Variants add a penalty on impossible outputs, R<sub>*</sub> < 0 or log Ṁ > 0 (`domain`), the physics loss on unlabeled observed spectra (`obs`), or adaptive GradNorm weights instead of a fixed λ (`gn`; Chen et al. 2018).

The training set is augmented ×4 to emulate observational effects (Doppler shift, broadening, veiling, continuum wobble, noise). Early stopping and LR scheduling follow the supervised validation loss only.

## Final model

`pgnn_ft` with λ<sub>max</sub> = 0.25: the baseline fine-tuned with the physics loss (`outputs/checkpoints/pgnn_ft_lam025_seed<S>.pt`, 5 seeds). MAE, mean ± std over seeds; best value per dataset in bold:

| Data | Model | T<sub>eff</sub> [K] | log g | R<sub>*</sub> [R<sub>⊙</sub>] |
|---|---|---|---|---|
| ISOSCELES test (3,345) | `baseline` | 684 ± 240 | **0.014** ± 0.011 | **0.54** ± 0.25 |
| | `pgnn_ft`, λ<sub>max</sub> = 0.25 (final) | 1,371 ± 48 | 0.074 ± 0.003 | 0.86 ± 0.05 |
| | `pgnn_ft_gn` | **656** ± 14 | 0.038 ± 0.004 | 0.76 ± 0.04 |
| IACOB (184) | `baseline` | 10,340 ± 2,800 | 0.40 ± 0.09 | 4.63 ± 0.15 |
| | `pgnn_ft`, λ<sub>max</sub> = 0.25 (final) | **3,460** ± 84 | **0.253** ± 0.003 | **3.46** ± 0.11 |
| | `pgnn_ft_gn` | 3,603 ± 120 | 0.258 ± 0.010 | 3.57 ± 0.19 |

All metrics, for every configuration and seed, are in `results/metrics.json`.

## Repository structure

```
pgnn/          model, losses, augmentation, training loop, evaluation
run.py         training and evaluation of all configurations and seeds
predict.py     predictions with the final model
data/          ISOSCELES grid, IACOB and UVES POP Hα profiles (see data/README.md)
outputs/       140 trained checkpoints and per-epoch training logs
results/       metrics of every checkpoint and final-model predictions
```

## Usage

Python ≥ 3.10. A GPU is recommended for training; prediction and evaluation run on CPU.

```bash
pip install -r requirements.txt

# Predict with the final model -> results/predictions_<data>.csv (mean and std over 5 seeds)
python predict.py --data iacob          # 184 IACOB stars, plus MAE against literature
python predict.py --data uvespop        # 12 UVES POP stars
python predict.py --data spectra.npy    # your own (N, 200) profiles, same grid as data/

# Re-evaluate the included checkpoints, no training -> outputs/results_<tag>.json
python run.py --eval-only --configs baseline pgnn_ft --lambda-max 0.25 \
              --seeds 42 123 2026 7 2024 --tag lam025
```

<details>
<summary><b>Training and configurations</b></summary>

`run.py` without `--eval-only` trains, then evaluates. **It overwrites the checkpoints and logs in `outputs/`.**

Options: `--configs` (default: all), `--seeds` (default: `42 123 2026`), `--lambda-max X` (overrides λ<sub>max</sub> and renames runs, e.g. `0.25` → `pgnn_ft_lam025`), `--tag T` (writes `outputs/results_T.json`), `--eval-only`.

Configurations (`pgnn/config.py`):

| Config | Init | Physics weight | Domain penalty | Physics on observed |
|---|---|---|---|---|
| `baseline` | random | — | — | — |
| `pgnn_ft` | `baseline` | ramp 0 → λ<sub>max</sub> over 10 epochs | — | — |
| `pgnn_scratch` | random | delay 10, ramp 20 epochs | — | — |
| `pgnn_domain` | random | delay 10, ramp 20 epochs | 0.1 | — |
| `*_obs` | as above | as above | as above | 0.01 |
| `*_gn` | as above | GradNorm (α = 1.5), same delay | as above | — |

`_ft` configs load `outputs/checkpoints/baseline_seed<S>.pt`. The reported models were trained with:

```bash
SEEDS="42 123 2026 7 2024"
PHYS="pgnn_ft pgnn_scratch pgnn_domain pgnn_ft_obs pgnn_scratch_obs pgnn_domain_obs"
python run.py --configs baseline --seeds $SEEDS
python run.py --configs $PHYS --lambda-max 0.25 --seeds $SEEDS
python run.py --configs pgnn_ft_gn pgnn_scratch_gn pgnn_domain_gn --seeds $SEEDS
for lam in 0.05 0.10 0.20 0.30 0.50; do
  python run.py --configs $PHYS --lambda-max $lam --seeds 42 123 2026
done
```

Retrained models are close to, but not bit-identical with, the included ones (GPU non-determinism).

</details>

## Author

**Santiago Anwandter** — Universidad Técnica Federico Santa María (UTFSM), Chile<br/>
Supervisor: **Dr. Raquel Pezoa** (UTFSM)
