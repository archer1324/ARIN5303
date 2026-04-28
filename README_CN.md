# EMBER 恶意软件检测与特征空间鲁棒性实验

本项目基于 EMBER 2018 特征空间，完成了一条从数据预处理、特征选择、模型训练、集成学习、对抗样本生成、鲁棒性评估到防御消融实验的完整研究流程。当前文档根据已经落盘的 notebook 输出和 `results/metrics` 中的 CSV 结果重写，不再使用旧的预期数值。

## 当前状态

- `data/processed/` 中已经存在完整特征、标准化特征、384 维特征、500 维特征和 PCA 特征。
- `notebooks/` 中包含 `00` 到 `06` 共 7 个实验 notebook。
- `results/models/` 中已经保存 10 个模型文件。
- `results/metrics/` 中已经保存 clean performance、attack generation、all-model robustness、defense ablation、feature shift 等结果。
- `results/plots/` 中已经保存模型对比、ROC、攻击概览、鲁棒性概览、防御分析和解释性图表。

## 项目结构

```text
d:\AIGC\test
+-- data
|   +-- ember2018
|   +-- processed
+-- notebooks
|   +-- 00_feature_selection.ipynb
|   +-- 01_eda_and_baseline.ipynb
|   +-- 02_advanced_models.ipynb
|   +-- 03_ensemble_strategies.ipynb
|   +-- 04_evasion_attacks.ipynb
|   +-- 05_comprehensive_robustness.ipynb
|   +-- 06_attack_defense_ablation.ipynb
+-- results
|   +-- metrics
|   +-- models
|   +-- plots
+-- src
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

## 实验主线

1. 使用官方 EMBER 2018 特征构建 full feature arrays。
2. 对 full feature arrays 做清洗、标准化和特征选择。
3. 训练 Random Forest、Neural Network、LightGBM、XGBoost、CatBoost。
4. 构建 Voting Ensemble、Stacking Ensemble 和 Autoencoder anomaly detector。
5. 在 full 和 384 两个特征空间生成 4 类 feature-space adversarial samples。
6. 对所有模型统一评估 clean、simple attacks 和 advanced attacks。
7. 对 LightGBM 与 Stacking 做强攻击 sweep、防御训练和解释性分析。

## 特征工程结果

来自 `results/metrics/feature_selection_summary.csv`：

| 特征集 | 维度 | 保留比例 | 理论维度加速 |
|---|---:|---:|---:|
| Full Features | 2381 | 100.00% | 1.00x |
| XGBoost | 384 | 16.13% | 6.20x |
| SelectKBest | 500 | 21.00% | 4.76x |
| PCA | 100 | 4.20% | 23.81x |

当前主实验主要使用 XGBoost 选择出的 384 维特征。这里采用当前 CSV 中的实际维度统计：384 维相当于 full feature 的 16.13%，理论计算维度约减少到原来的六分之一。

## Clean 数据性能

来自 `baseline_metrics.csv`、`advanced_models_metrics.csv` 和 `ensemble_comparison.csv`：

| 模型 | 类别 | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| LightGBM | advanced | 0.9693 | 0.9705 | 0.9699 | 0.9699 | 0.9950 |
| Stacking Ensemble | ensemble | 0.9646 | 0.9732 | 0.9689 | 0.9687 | 0.9941 |
| Voting Ensemble | ensemble | 0.9491 | 0.9645 | 0.9568 | 0.9564 | 0.9916 |
| Neural Network | baseline | 0.9466 | 0.9601 | 0.9533 | 0.9530 | 0.9851 |
| Random Forest | baseline | 0.9396 | 0.9463 | 0.9430 | 0.9428 | 0.9874 |
| XGBoost | advanced | 0.9169 | 0.9552 | 0.9357 | 0.9343 | 0.9839 |
| CatBoost | advanced | 0.9149 | 0.9539 | 0.9340 | 0.9326 | 0.9836 |

关键结论：

- LightGBM 是当前 clean test 上 F1 最高的模型，F1 为 `0.9699`。
- Stacking Ensemble 的 recall 最高，为 `0.9732`，但 F1 为 `0.9689`，略低于 LightGBM。
- Voting Ensemble 的 F1 为 `0.9568`，没有超过最佳单模型。
- Neural Network clean F1 为 `0.9533`，低于 LightGBM/Stacking，但在本轮 feature-space attack 鲁棒性指标中表现最稳定。

## 对抗样本生成

来自 `results/metrics/attack_generation_summary.csv`：

| 特征空间 | 攻击类型 | 攻击名称 | 每类样本数 |
|---|---|---|---:|
| full | simple | padding | 100,000 |
| full | simple | feature_perturbation | 100,000 |
| full | advanced | constrained_sparse | 100,000 |
| full | advanced | benign_direction | 100,000 |
| 384 | simple | padding | 100,000 |
| 384 | simple | feature_perturbation | 100,000 |
| 384 | advanced | constrained_sparse | 100,000 |
| 384 | advanced | benign_direction | 100,000 |

这些样本保存在 `data/processed/adversarial_samples/`。它们是特征空间攻击样本，不等同于已经重新构造出的真实 PE 文件。

## 全模型鲁棒性结果

来自 `results/metrics/robustness_all_models_summary.csv`：

| 模型 | 类别 | 攻击类别 | 平均 detection drop | 平均 F1 drop | 平均 evasion success |
|---|---|---|---:|---:|---:|
| NeuralNetwork | baseline | advanced | -2.81% | -1.45% | 0.0080 |
| NeuralNetwork | baseline | simple | -2.80% | -1.44% | 0.0090 |
| Stacking | ensemble | advanced | 51.62% | 35.49% | 0.5209 |
| Stacking | ensemble | simple | 53.26% | 37.03% | 0.5373 |
| LightGBM | advanced | advanced | 52.45% | 36.23% | 0.5286 |
| LightGBM | advanced | simple | 54.46% | 38.18% | 0.5487 |
| Voting | ensemble | advanced | 75.61% | 61.79% | 0.7562 |
| Voting | ensemble | simple | 80.20% | 68.48% | 0.8023 |
| RandomForest | baseline | advanced | 99.80% | 99.62% | 0.9980 |
| RandomForest | baseline | simple | 99.86% | 99.74% | 0.9987 |
| XGBoost | advanced | advanced | 78.13% | 65.53% | 0.7813 |
| XGBoost | advanced | simple | 82.03% | 71.43% | 0.8207 |
| CatBoost | advanced | advanced | 99.81% | 99.65% | 0.9981 |
| CatBoost | advanced | simple | 99.84% | 99.70% | 0.9984 |
| Autoencoder | anomaly | advanced | 97.48% | 97.36% | 0.9984 |
| Autoencoder | anomaly | simple | 92.80% | 92.47% | 0.9964 |

解释时需要注意：

- Neural Network 在当前生成攻击下 detection/F1 drop 最小，但 clean F1 不如 LightGBM 和 Stacking。
- LightGBM 和 Stacking 是 clean 数据上的强模型，但在当前 feature-space attack 下 detection drop 约 52%。
- Random Forest、CatBoost、Autoencoder 在这些攻击样本上的检测能力下降非常明显。
- 这些结论只针对当前 notebook 中生成的 feature-space attacks，不应泛化为所有现实恶意软件规避攻击。

## 防御消融实验

来自 `results/metrics/defense_comparison.csv`：

| 模型 | Clean F1 | constrained_sparse_strong F1 | benign_direction_strong F1 | 强攻击 evasion success |
|---|---:|---:|---:|---:|
| LightGBM | 0.9699 | 0.6129 | 0.6018 | 约 0.53-0.55 |
| LightGBM_adv_trained | 0.6940 | 0.7579 | 0.7579 | 0.00 |
| Stacking | 0.9689 | 0.6230 | 0.6153 | 约 0.52-0.53 |
| Stacking_defended_variant | 0.6878 | 0.7464 | 0.7464 | 0.00 |

防御结论：

- Adversarial training 明显牺牲 clean F1。
- 防御后的 LightGBM 和 Stacking variant 在强攻击下 F1 高于原模型。
- 当前强攻击设置下，防御模型的 evasion success rate 为 0。
- 这是一个防御方向的消融实验，不代表已经得到 clean 与 robustness 同时最优的模型。

## 运行顺序

如果只是查看现有结果，不需要重新运行 notebook，直接查看 `results/metrics/` 和 `results/plots/` 即可。

如果要复现实验，建议顺序如下：

1. `preprocess_ember.py`
2. `notebooks/00_feature_selection.ipynb`
3. `notebooks/01_eda_and_baseline.ipynb`
4. `notebooks/02_advanced_models.ipynb`
5. `notebooks/03_ensemble_strategies.ipynb`
6. `notebooks/04_evasion_attacks.ipynb`
7. `notebooks/05_comprehensive_robustness.ipynb`
8. `notebooks/06_attack_defense_ablation.ipynb`

## 内存注意事项

`data/processed/` 中的主要大文件包括：

| 文件 | 用途 |
|---|---|
| `X_train_scaled.npy` | 标准化 full train features，约 5.7 GB |
| `X_test_scaled.npy` | 标准化 full test features，约 1.9 GB |
| `X_train_xgboost_384.npy` | 384D train features，约 0.9 GB |
| `X_test_xgboost_384.npy` | 384D test features，约 0.3 GB |

鲁棒性工具中的 `load_processed_feature_sets()` 默认使用 NumPy memory mapping 读取大矩阵，避免初始化阶段一次性加载数 GB 数据。如果在 notebook 中看到旧的 `MemoryError` 输出，建议重启 kernel 后重新运行相关 cell。

## 关键输出

| 文件 | 说明 |
|---|---|
| `results/metrics/feature_selection_summary.csv` | 特征压缩结果 |
| `results/metrics/baseline_metrics.csv` | Random Forest 与 Neural Network 指标 |
| `results/metrics/advanced_models_metrics.csv` | LightGBM、XGBoost、CatBoost 指标 |
| `results/metrics/ensemble_comparison.csv` | advanced + ensemble clean 指标 |
| `results/metrics/attack_generation_summary.csv` | 对抗样本统计 |
| `results/metrics/robustness_all_models.csv` | 全模型逐攻击评估表 |
| `results/metrics/robustness_all_models_summary.csv` | 全模型鲁棒性聚合表 |
| `results/metrics/defense_comparison.csv` | 防御消融结果 |
| `results/metrics/feature_shift_analysis.csv` | 强攻击下的特征偏移分析 |

## 已知状态

- `06_attack_defense_ablation.ipynb` 文件中仍保留过一次旧的 `MemoryError` 输出，但 `defense_comparison.csv`、`feature_shift_analysis.csv` 和相关图表已经生成。文档以落盘 CSV 为准。
- 如果 notebook 内嵌显示与 CSV 不一致，以 `results/metrics/*.csv` 为准。
- 本项目主要是研究型实验仓库，不是生产级恶意软件扫描服务。
