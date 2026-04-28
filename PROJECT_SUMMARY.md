# 项目最终总结

本项目已经完成从 EMBER 2018 数据处理到模型训练、集成学习、对抗攻击生成、全模型鲁棒性评估和防御消融分析的完整实验链路。本文档基于当前目录下已经生成的文件和 `results/metrics` 中的 CSV 结果整理。

## 1. 完成情况

### 数据与特征

- 已生成 official full arrays：
  - `data/processed/X_train_full_2351.npy`
  - `data/processed/X_test_full_2351.npy`
- 已生成标准化 full features：
  - `data/processed/X_train_scaled.npy`
  - `data/processed/X_test_scaled.npy`
- 已生成降维特征：
  - `data/processed/X_train_xgboost_384.npy`
  - `data/processed/X_test_xgboost_384.npy`
  - `data/processed/X_train_selectkbest_500.npy`
  - `data/processed/X_test_selectkbest_500.npy`
  - `data/processed/X_train_pca_100.npy`
  - `data/processed/X_test_pca_100.npy`

特征压缩结果：

| 方法 | 维度 | 保留比例 | 理论维度加速 |
|---|---:|---:|---:|
| Full Features | 2381 | 100.00% | 1.00x |
| XGBoost | 384 | 16.13% | 6.20x |
| SelectKBest | 500 | 21.00% | 4.76x |
| PCA | 100 | 4.20% | 23.81x |

### 模型

已保存 10 个模型：

| 文件 | 模型 |
|---|---|
| `01_baseline_rf.pkl` | Random Forest |
| `02_baseline_nn.pth` | Neural Network |
| `03_lightgbm_optimized.pkl` | LightGBM |
| `04_xgboost_base.pkl` | XGBoost |
| `05_catboost_base.pkl` | CatBoost |
| `06_autoencoder.pth` | Autoencoder |
| `07_voting_ensemble.pkl` | Voting Ensemble |
| `08_stacking_ensemble.pkl` | Stacking Ensemble |
| `09_lightgbm_adv_trained.pkl` | Defended LightGBM |
| `10_stacking_defended_variant.pkl` | Defended Stacking Variant |

### Notebook

已覆盖 7 个实验阶段：

| Notebook | 阶段 |
|---|---|
| `00_feature_selection.ipynb` | 特征选择与降维 |
| `01_eda_and_baseline.ipynb` | EDA 与 baseline 模型 |
| `02_advanced_models.ipynb` | LightGBM、XGBoost、CatBoost |
| `03_ensemble_strategies.ipynb` | Voting、Stacking、Autoencoder |
| `04_evasion_attacks.ipynb` | 对抗样本生成 |
| `05_comprehensive_robustness.ipynb` | 全模型鲁棒性评估 |
| `06_attack_defense_ablation.ipynb` | 强攻击、防御训练与解释分析 |

## 2. Clean 数据实验结论

当前 clean test 上，主要模型指标如下：

| 模型 | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| LightGBM | 0.9693 | 0.9705 | 0.9699 | 0.9950 |
| Stacking Ensemble | 0.9646 | 0.9732 | 0.9689 | 0.9941 |
| Voting Ensemble | 0.9491 | 0.9645 | 0.9568 | 0.9916 |
| Neural Network | 0.9466 | 0.9601 | 0.9533 | 0.9851 |
| Random Forest | 0.9396 | 0.9463 | 0.9430 | 0.9874 |
| XGBoost | 0.9169 | 0.9552 | 0.9357 | 0.9839 |
| CatBoost | 0.9149 | 0.9539 | 0.9340 | 0.9836 |

结论：

- LightGBM 是当前 clean test 的最高 F1 模型。
- Stacking Ensemble 的 recall 最高，但 F1 略低于 LightGBM。
- Voting Ensemble 没有超过最佳单模型。
- Neural Network 是 baseline 里表现最好的模型。

## 3. 对抗攻击生成总结

`04_evasion_attacks.ipynb` 已生成 8 组攻击 payload：

| 特征空间 | 攻击 | 类别 | 样本数 |
|---|---|---|---:|
| full | padding | simple | 100,000 |
| full | feature_perturbation | simple | 100,000 |
| full | constrained_sparse | advanced | 100,000 |
| full | benign_direction | advanced | 100,000 |
| 384 | padding | simple | 100,000 |
| 384 | feature_perturbation | simple | 100,000 |
| 384 | constrained_sparse | advanced | 100,000 |
| 384 | benign_direction | advanced | 100,000 |

攻击结果保存到：

- `data/processed/adversarial_samples/full/`
- `data/processed/adversarial_samples/384/`
- `results/metrics/attack_generation_summary.csv`
- `results/plots/attack_generation_overview.png`

## 4. 全模型鲁棒性总结

`05_comprehensive_robustness.ipynb` 输出：

- `results/metrics/robustness_all_models.csv`
- `results/metrics/robustness_all_models.json`
- `results/metrics/robustness_all_models_summary.csv`
- `results/plots/robustness_all_models_overview.png`

核心观察：

| 模型 | 攻击类别 | 平均 detection drop | 平均 F1 drop | 平均 evasion success |
|---|---|---:|---:|---:|
| NeuralNetwork | advanced | -2.81% | -1.45% | 0.0080 |
| NeuralNetwork | simple | -2.80% | -1.44% | 0.0090 |
| Stacking | advanced | 51.62% | 35.49% | 0.5209 |
| Stacking | simple | 53.26% | 37.03% | 0.5373 |
| LightGBM | advanced | 52.45% | 36.23% | 0.5286 |
| LightGBM | simple | 54.46% | 38.18% | 0.5487 |
| Voting | advanced | 75.61% | 61.79% | 0.7562 |
| Voting | simple | 80.20% | 68.48% | 0.8023 |

解释：

- Neural Network 在当前攻击设置下 drop 最小，但 clean F1 不是最高。
- LightGBM 和 Stacking clean performance 很强，但 feature-space attacks 下 detection rate 下降明显。
- 对鲁棒性结论必须加限定条件：这些攻击是在特征空间构造的，不等同于所有现实 PE 文件规避攻击。

## 5. 防御消融总结

`06_attack_defense_ablation.ipynb` 对 LightGBM 与 Stacking 做了强攻击和防御变体分析。主要输出：

- `results/metrics/attack_sweep_lightgbm.csv`
- `results/metrics/attack_sweep_stacking.csv`
- `results/metrics/defense_comparison.csv`
- `results/metrics/feature_shift_analysis.csv`
- `results/plots/attack_sweep_lightgbm_stacking.png`
- `results/plots/feature_shift_lightgbm.png`
- `results/plots/shap_clean_vs_attack.png`

防御结果：

| 模型 | Clean F1 | 强攻击 F1 范围 | 结论 |
|---|---:|---:|---|
| LightGBM | 0.9699 | 0.6018-0.6129 | clean 强，攻击下下降明显 |
| LightGBM_adv_trained | 0.6940 | 0.7579 | clean 下降，强攻击下更稳 |
| Stacking | 0.9689 | 0.6153-0.6230 | clean 强，攻击下下降明显 |
| Stacking_defended_variant | 0.6878 | 0.7464 | clean 下降，强攻击下更稳 |

防御实验说明：

- 对抗训练不是无成本提升。
- 它显著降低 clean F1。
- 在当前 strong attacks 下，它提升 attack F1，并将 evasion success rate 降到 0。

## 6. 代码模块总结

| 模块 | 功能 |
|---|---|
| `official_ember_pipeline.py` | 官方 EMBER full arrays 验证与路径管理 |
| `feature_engineering.py` | 特征标准化、选择和降维 |
| `baseline_models.py` | Random Forest 与 Neural Network |
| `advanced_models.py` | LightGBM、XGBoost、CatBoost |
| `ensemble_strategies.py` | Voting 与 Stacking |
| `autoencoder.py` | Autoencoder anomaly detector |
| `adversarial.py` | 特征空间攻击生成 |
| `adversarial_defense.py` | 对抗训练与防御变体 |
| `research_robustness.py` | 全模型鲁棒性评估工具 |
| `robustness_eval.py` | 早期鲁棒性评估工具 |
| `visualization.py` | 可视化与报告辅助 |
| `utils.py` | 通用指标和工具 |

## 7. 最终结论

本项目当前已经形成完整实验闭环：

- 数据处理完整，包含 full、384D、500D 和 PCA 特征。
- 模型训练完整，覆盖 baseline、advanced、ensemble、anomaly detector 和 defended variants。
- clean 数据上，LightGBM 是最高 F1 模型，Stacking 是最高 recall 模型。
- feature-space attack 下，Neural Network 表现出最低 drop，但 clean F1 较低。
- LightGBM 与 Stacking 是 clean 性能最强的两个主模型，但需要防御策略来改善攻击场景下的表现。
- Adversarial training 在当前实验中有效降低强攻击 evasion success，但代价是 clean F1 大幅下降。

因此，项目的核心价值不只是“训练一个最高分模型”，而是提供了一套可复现的 malware detection robustness analysis pipeline，可以比较 clean performance、attack vulnerability 和 defense trade-off。

## 8. 已知注意事项

- `06_attack_defense_ablation.ipynb` 文件中仍保存一次旧的 MemoryError 输出，但防御实验 CSV 和图表已生成。
- 文档结论以 `results/metrics/*.csv` 为准。
- 本项目的攻击实验是特征空间实验，不能直接声明覆盖所有真实 PE 文件层面的规避策略。
