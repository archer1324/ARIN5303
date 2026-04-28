# EMBER Malware Detection and Feature-Space Robustness Study

This repository contains an end-to-end malware detection experiment on the EMBER 2018 feature space. It covers data preprocessing, feature selection, baseline and advanced models, ensemble learning, adversarial feature-space attacks, all-model robustness evaluation, and a small adversarial-defense ablation.

The current documentation reflects the completed run whose artifacts are stored under `results/` and `data/processed/`. Metrics in this README are taken from the CSV files in `results/metrics/`.

## Current Status

- Processed EMBER feature arrays are present in `data/processed/`.
- Seven notebooks are available under `notebooks/`, from feature selection through defense ablation.
- Ten model artifacts are saved under `results/models/`.
- Final metrics, attack payload summaries, robustness tables, and defense results are saved under `results/metrics/`.
- Plots for model comparison, attacks, robustness, feature shift, and SHAP-style interpretation are saved under `results/plots/`.

## Repository Layout

```text
.
+-- data/
|   +-- ember2018/                  # Raw EMBER data location, when rebuilding from scratch
|   +-- processed/                  # Processed arrays and generated adversarial samples
+-- notebooks/
|   +-- 00_feature_selection.ipynb
|   +-- 01_eda_and_baseline.ipynb
|   +-- 02_advanced_models.ipynb
|   +-- 03_ensemble_strategies.ipynb
|   +-- 04_evasion_attacks.ipynb
|   +-- 05_comprehensive_robustness.ipynb
|   +-- 06_attack_defense_ablation.ipynb
+-- results/
|   +-- metrics/
|   +-- models/
|   +-- plots/
+-- src/
|   +-- advanced_models.py
|   +-- adversarial.py
|   +-- adversarial_defense.py
|   +-- autoencoder.py
|   +-- baseline_models.py
|   +-- ensemble_strategies.py
|   +-- feature_engineering.py
|   +-- official_ember_pipeline.py
|   +-- research_robustness.py
|   +-- robustness_eval.py
|   +-- utils.py
|   +-- visualization.py
+-- preprocess_ember.py
+-- requirements.txt
+-- setup_environment.py
```

## Main Results

### Feature Sets

From `results/metrics/feature_selection_summary.csv`:

| Feature set | Dimensions | Retention | Approx. dimensional speedup |
|---|---:|---:|---:|
| Full features | 2381 | 100.00% | 1.00x |
| XGBoost selected | 384 | 16.13% | 6.20x |
| SelectKBest | 500 | 21.00% | 4.76x |
| PCA | 100 | 4.20% | 23.81x |

The main advanced, ensemble, attack, and defense experiments use the 384-dimensional XGBoost-selected feature set where possible.

### Clean Test Performance

From `baseline_metrics.csv`, `advanced_models_metrics.csv`, and `ensemble_comparison.csv`:

| Model | Group | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| LightGBM | Advanced | 0.9693 | 0.9705 | 0.9699 | 0.9699 | 0.9950 |
| Stacking Ensemble | Ensemble | 0.9646 | 0.9732 | 0.9689 | 0.9687 | 0.9941 |
| Voting Ensemble | Ensemble | 0.9491 | 0.9645 | 0.9568 | 0.9564 | 0.9916 |
| Neural Network | Baseline | 0.9466 | 0.9601 | 0.9533 | 0.9530 | 0.9851 |
| Random Forest | Baseline | 0.9396 | 0.9463 | 0.9430 | 0.9428 | 0.9874 |
| XGBoost | Advanced | 0.9169 | 0.9552 | 0.9357 | 0.9343 | 0.9839 |
| CatBoost | Advanced | 0.9149 | 0.9539 | 0.9340 | 0.9326 | 0.9836 |

Key clean-data conclusion: LightGBM is the highest-F1 model in this run. Stacking has the highest recall, but its F1 is slightly below LightGBM. The documentation uses that corrected ranking throughout.

### Adversarial Attack Generation

Notebook `04_evasion_attacks.ipynb` generated attack payloads for both `full` and `384` feature spaces:

| Feature space | Attacks | Malware samples per attack |
|---|---|---:|
| full | padding, feature_perturbation, constrained_sparse, benign_direction | 100,000 |
| 384 | padding, feature_perturbation, constrained_sparse, benign_direction | 100,000 |

The payloads are stored under `data/processed/adversarial_samples/`, and their summary statistics are stored in `results/metrics/attack_generation_summary.csv`.

### Robustness Evaluation

From `results/metrics/robustness_all_models_summary.csv`:

| Model | Group | Attack category | Mean detection drop | Mean F1 drop | Mean evasion success |
|---|---|---|---:|---:|---:|
| NeuralNetwork | Baseline | advanced | -2.81% | -1.45% | 0.0080 |
| NeuralNetwork | Baseline | simple | -2.80% | -1.44% | 0.0090 |
| Stacking | Ensemble | advanced | 51.62% | 35.49% | 0.5209 |
| Stacking | Ensemble | simple | 53.26% | 37.03% | 0.5373 |
| LightGBM | Advanced | advanced | 52.45% | 36.23% | 0.5286 |
| LightGBM | Advanced | simple | 54.46% | 38.18% | 0.5487 |
| Voting | Ensemble | advanced | 75.61% | 61.79% | 0.7562 |
| Voting | Ensemble | simple | 80.20% | 68.48% | 0.8023 |

In this feature-space attack setup, the Neural Network has the smallest detection/F1 drop, while LightGBM and Stacking remain the strongest clean-data detectors but lose roughly half of their detection rate under the generated attacks. This is an observation about the current synthetic feature-space attacks and should not be generalized to all real PE-file evasion settings.

### Defense Ablation

Notebook `06_attack_defense_ablation.ipynb` evaluates a defended LightGBM and a defended Stacking variant against stronger 384-dimensional attacks. From `results/metrics/defense_comparison.csv`:

| Model | Clean F1 | Strong constrained sparse F1 | Strong benign direction F1 | Evasion success under strong attacks |
|---|---:|---:|---:|---:|
| LightGBM | 0.9699 | 0.6129 | 0.6018 | about 0.53-0.55 |
| LightGBM_adv_trained | 0.6940 | 0.7579 | 0.7579 | 0.00 |
| Stacking | 0.9689 | 0.6230 | 0.6153 | about 0.52-0.53 |
| Stacking_defended_variant | 0.6878 | 0.7464 | 0.7464 | 0.00 |

The defended models trade clean performance for attack-time recall and F1. In this run, adversarial training removes successful evasion for the two strong attacks, but at a large cost to clean F1.

## Reproducing the Workflow

Start from the project root:

```powershell
cd d:\AIGC\test
.\.venv\Scripts\activate
pip install -r requirements.txt
```

If rebuilding from raw EMBER 2018 files, place the raw dataset under `data/ember2018/`, then run:

```powershell
python preprocess_ember.py
```

Run notebooks in this order:

1. `notebooks/00_feature_selection.ipynb`
2. `notebooks/01_eda_and_baseline.ipynb`
3. `notebooks/02_advanced_models.ipynb`
4. `notebooks/03_ensemble_strategies.ipynb`
5. `notebooks/04_evasion_attacks.ipynb`
6. `notebooks/05_comprehensive_robustness.ipynb`
7. `notebooks/06_attack_defense_ablation.ipynb`

The full feature arrays are large. `src/research_robustness.py` uses NumPy memory mapping for large feature arrays by default, which avoids loading the full 5 GB training matrix into RAM during robustness workflows.

## Core Modules

| Module | Purpose |
|---|---|
| `official_ember_pipeline.py` | Project path resolution and verified full EMBER array loading |
| `feature_engineering.py` | Scaling, XGBoost feature selection, SelectKBest, PCA |
| `baseline_models.py` | Random Forest and PyTorch neural network baselines |
| `advanced_models.py` | LightGBM, XGBoost, CatBoost training helpers |
| `ensemble_strategies.py` | Soft voting and stacking ensembles |
| `autoencoder.py` | Autoencoder anomaly detector |
| `adversarial.py` | Feature-space adversarial sample generation |
| `adversarial_defense.py` | Adversarial training and defended model variants |
| `research_robustness.py` | Unified loading, attack payload handling, and robustness evaluation |
| `robustness_eval.py` | Earlier robustness utility layer |
| `visualization.py` | Plotting and report helpers |
| `utils.py` | Shared metrics and utility functions |

## Important Output Files

| Path | Description |
|---|---|
| `results/metrics/ensemble_comparison.csv` | Clean performance for advanced and ensemble models |
| `results/metrics/robustness_all_models.csv` | Full clean/attacked evaluation table |
| `results/metrics/robustness_all_models_summary.csv` | Aggregated robustness summary |
| `results/metrics/defense_comparison.csv` | LightGBM/Stacking defense ablation |
| `results/metrics/feature_shift_analysis.csv` | Top shifted 384D features under the strong sparse attack |
| `results/plots/robustness_all_models_overview.png` | All-model robustness visualization |
| `results/plots/attack_sweep_lightgbm_stacking.png` | Attack-strength sweeps |
| `results/plots/feature_shift_lightgbm.png` | Feature-shift plot |
| `results/plots/shap_clean_vs_attack.png` | SHAP-style clean vs attacked comparison |

## Known Notes

- `06_attack_defense_ablation.ipynb` may still contain an old saved `MemoryError` output in the notebook file. The result files from that stage have been generated and are the source of truth for the documentation.
- Robustness conclusions depend on the generated feature-space attacks and the saved models. They should be interpreted as controlled experimental results, not as a guarantee for arbitrary real-world PE modifications.
- CSV files in `results/metrics/` are treated as authoritative when notebook displays and saved metrics disagree.
