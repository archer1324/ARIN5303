# Notebook 输出总结报告

本报告逐个总结 `notebooks/` 下 `00` 到 `06` 的实验目的、主要输入、主要输出和关键结论。所有数值以 `results/metrics/*.csv` 为准。

## 1. 总览

| Notebook | 状态 | 主要输出 |
|---|---|---|
| `00_feature_selection.ipynb` | 已运行 | 特征选择结果、标准化数组、384D/500D/PCA 数组 |
| `01_eda_and_baseline.ipynb` | 已运行 | baseline 指标、标签分布、ROC、混淆矩阵 |
| `02_advanced_models.ipynb` | 已运行 | LightGBM/XGBoost/CatBoost 指标和模型 |
| `03_ensemble_strategies.ipynb` | 已运行，最后动态结论 cell 可重新运行刷新显示 | Voting/Stacking/Autoencoder 模型和 ensemble 指标 |
| `04_evasion_attacks.ipynb` | 已运行 | full/384 攻击 payload 和攻击摘要 |
| `05_comprehensive_robustness.ipynb` | 已运行 | 全模型鲁棒性矩阵和概览图 |
| `06_attack_defense_ablation.ipynb` | 结果已生成，文件中保留旧 MemoryError 输出 | attack sweep、防御对比、feature shift、SHAP-style 图 |

## 2. `00_feature_selection.ipynb`

### 目标

- 加载并校验 EMBER full feature arrays。
- 清洗标签并标准化 full features。
- 生成 XGBoost 384D、SelectKBest 500D、PCA 100D 三套降维特征。
- 保存特征选择映射和摘要表。

### 主要输出

| 输出 | 路径 |
|---|---|
| 标准化 train features | `data/processed/X_train_scaled.npy` |
| 标准化 test features | `data/processed/X_test_scaled.npy` |
| 384D train features | `data/processed/X_train_xgboost_384.npy` |
| 384D test features | `data/processed/X_test_xgboost_384.npy` |
| 500D train features | `data/processed/X_train_selectkbest_500.npy` |
| 500D test features | `data/processed/X_test_selectkbest_500.npy` |
| PCA train features | `data/processed/X_train_pca_100.npy` |
| PCA test features | `data/processed/X_test_pca_100.npy` |
| 特征选择映射 | `results/metrics/feature_selection.pkl` |
| 特征选择摘要 | `results/metrics/feature_selection_summary.csv` |
| top features 图 | `results/plots/top_features.png` |

### 关键结果

| 方法 | 维度 | 保留比例 | 理论维度加速 |
|---|---:|---:|---:|
| Full Features | 2381 | 100.00% | 1.00x |
| XGBoost | 384 | 16.13% | 6.20x |
| SelectKBest | 500 | 21.00% | 4.76x |
| PCA | 100 | 4.20% | 23.81x |

## 3. `01_eda_and_baseline.ipynb`

### 目标

- 查看标签分布和基础数据状态。
- 训练 Random Forest 和 Neural Network。
- 输出 baseline clean performance。

### 主要输出

| 输出 | 路径 |
|---|---|
| baseline 指标 | `results/metrics/baseline_metrics.csv` |
| Random Forest 模型 | `results/models/01_baseline_rf.pkl` |
| Neural Network 模型 | `results/models/02_baseline_nn.pth` |
| 标签分布图 | `results/plots/label_distribution.png` |
| NN 训练曲线 | `results/plots/nn_training_history.png` |
| baseline ROC | `results/plots/baseline_roc_curves.png` |
| baseline 混淆矩阵 | `results/plots/baseline_confusion_matrices.png` |

### 关键结果

| 模型 | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9396 | 0.9463 | 0.9430 | 0.9428 | 0.9874 |
| Neural Network | 0.9466 | 0.9601 | 0.9533 | 0.9530 | 0.9851 |

Neural Network 是当前 baseline 中 F1 更高的模型。

## 4. `02_advanced_models.ipynb`

### 目标

- 在 384D 特征上训练 LightGBM、XGBoost、CatBoost。
- 对 LightGBM 进行 Optuna 优化。
- 输出 advanced models 的 clean performance 和特征重要性。

### 主要输出

| 输出 | 路径 |
|---|---|
| advanced 模型指标 | `results/metrics/advanced_models_metrics.csv` |
| LightGBM 模型 | `results/models/03_lightgbm_optimized.pkl` |
| XGBoost 模型 | `results/models/04_xgboost_base.pkl` |
| CatBoost 模型 | `results/models/05_catboost_base.pkl` |
| advanced 对比图 | `results/plots/advanced_models_comparison.png` |
| advanced ROC 图 | `results/plots/advanced_models_roc.png` |
| LightGBM 特征重要性图 | `results/plots/lightgbm_feature_importance.png` |

### 关键结果

| 模型 | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0.9693 | 0.9705 | 0.9699 | 0.9699 | 0.9950 |
| XGBoost | 0.9169 | 0.9552 | 0.9357 | 0.9343 | 0.9839 |
| CatBoost | 0.9149 | 0.9539 | 0.9340 | 0.9326 | 0.9836 |

LightGBM 是当前最佳 advanced single model。

## 5. `03_ensemble_strategies.ipynb`

### 目标

- 训练 Autoencoder anomaly detector。
- 构建 Voting Ensemble 和 Stacking Ensemble。
- 对 advanced 和 ensemble 模型做 clean performance 对比。

### 主要输出

| 输出 | 路径 |
|---|---|
| ensemble 指标 | `results/metrics/ensemble_comparison.csv` |
| Autoencoder 模型 | `results/models/06_autoencoder.pth` |
| Voting 模型 | `results/models/07_voting_ensemble.pkl` |
| Stacking 模型 | `results/models/08_stacking_ensemble.pkl` |
| ensemble F1 图 | `results/plots/ensemble_comparison.png` |
| ensemble ROC 图 | `results/plots/ensemble_roc_curves.png` |

### 关键结果

| 模型 | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0.9693 | 0.9705 | 0.9699 | 0.9699 | 0.9950 |
| Stacking Ensemble | 0.9646 | 0.9732 | 0.9689 | 0.9687 | 0.9941 |
| Voting Ensemble | 0.9491 | 0.9645 | 0.9568 | 0.9564 | 0.9916 |

结论：

- LightGBM 是当前 F1 最佳。
- Stacking Ensemble recall 最高，但 F1 略低于 LightGBM。
- Voting Ensemble 没有超过最佳单模型。

## 6. `04_evasion_attacks.ipynb`

### 目标

- 在 full 和 384D 两个特征空间生成 adversarial samples。
- 覆盖 simple 和 advanced 两类攻击。
- 保存 attack payloads 和 summary。

### 主要输出

| 输出 | 路径 |
|---|---|
| full-space payloads | `data/processed/adversarial_samples/full/*.pkl` |
| 384D payloads | `data/processed/adversarial_samples/384/*.pkl` |
| 攻击摘要 CSV | `results/metrics/attack_generation_summary.csv` |
| 攻击摘要 JSON | `results/metrics/attack_generation_summary.json` |
| 攻击概览图 | `results/plots/attack_generation_overview.png` |

### 关键结果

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

## 7. `05_comprehensive_robustness.ipynb`

### 目标

- 加载全部模型和已保存攻击 payload。
- 在 clean、simple attacks 和 advanced attacks 下统一评估。
- 输出全模型鲁棒性矩阵和聚合摘要。

### 主要输出

| 输出 | 路径 |
|---|---|
| 全模型鲁棒性表 | `results/metrics/robustness_all_models.csv` |
| 全模型鲁棒性 JSON | `results/metrics/robustness_all_models.json` |
| 聚合摘要 | `results/metrics/robustness_all_models_summary.csv` |
| 鲁棒性概览图 | `results/plots/robustness_all_models_overview.png` |

### 关键结果

| 模型 | 攻击类别 | mean detection drop | mean F1 drop | mean evasion success |
|---|---|---:|---:|---:|
| NeuralNetwork | advanced | -2.81% | -1.45% | 0.0080 |
| NeuralNetwork | simple | -2.80% | -1.44% | 0.0090 |
| Stacking | advanced | 51.62% | 35.49% | 0.5209 |
| Stacking | simple | 53.26% | 37.03% | 0.5373 |
| LightGBM | advanced | 52.45% | 36.23% | 0.5286 |
| LightGBM | simple | 54.46% | 38.18% | 0.5487 |

结论：

- 当前 feature-space attack 设置下，Neural Network 的 drop 最小。
- LightGBM 和 Stacking clean performance 最强，但攻击下检测率下降明显。
- 这些结论需要限定在当前生成攻击和特征空间实验中。

## 8. `06_attack_defense_ablation.ipynb`

### 目标

- 对 LightGBM 和 Stacking 做 attack strength sweep。
- 构造 defended LightGBM 和 defended Stacking variant。
- 对强攻击下的 feature shift 和 SHAP-style 差异做解释分析。

### 主要输出

| 输出 | 路径 |
|---|---|
| LightGBM attack sweep | `results/metrics/attack_sweep_lightgbm.csv` |
| Stacking attack sweep | `results/metrics/attack_sweep_stacking.csv` |
| 防御对比 | `results/metrics/defense_comparison.csv` |
| 特征偏移分析 | `results/metrics/feature_shift_analysis.csv` |
| sweep 图 | `results/plots/attack_sweep_lightgbm_stacking.png` |
| feature shift 图 | `results/plots/feature_shift_lightgbm.png` |
| SHAP-style 图 | `results/plots/shap_clean_vs_attack.png` |

### 关键结果

| 模型 | Clean F1 | Strong constrained sparse F1 | Strong benign direction F1 | Evasion success |
|---|---:|---:|---:|---:|
| LightGBM | 0.9699 | 0.6129 | 0.6018 | 约 0.53-0.55 |
| LightGBM_adv_trained | 0.6940 | 0.7579 | 0.7579 | 0.00 |
| Stacking | 0.9689 | 0.6230 | 0.6153 | 约 0.52-0.53 |
| Stacking_defended_variant | 0.6878 | 0.7464 | 0.7464 | 0.00 |

说明：

- notebook 文件中仍保存一次旧的 MemoryError 输出。
- 但 `defense_comparison.csv`、`feature_shift_analysis.csv` 和相关图表已经生成。
- 本报告以落盘 CSV 和 plot 为准。

## 9. 最终说明

整个 notebook 链路已经形成完整研究闭环。当前最重要的修正是：LightGBM 是当前最高 F1 模型，Stacking 的优势是 recall 更高。鲁棒性结论也必须以当前 CSV 为准，谨慎限定在 feature-space attack 实验范围内。
