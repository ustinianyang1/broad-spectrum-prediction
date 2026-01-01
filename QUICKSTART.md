# 快速入门指南

## 项目简介

抗菌药物分类模型是一个基于分子指纹的机器学习项目，用于预测化合物对不同病原体的抗菌活性。该项目使用随机森林分类器，结合SMOTE技术处理数据不平衡问题，能够将化合物分类为革兰氏阳性菌、革兰氏阴性菌、真菌、抗酸菌或无活性。

## 快速安装

### 环境要求
- Python 3.7 或更高版本
- pip 包管理器

### 安装依赖

在项目根目录下运行以下命令：

```bash
pip install pandas numpy rdkit scikit-learn imbalanced-learn
```

### RDKit 安装

根据您的操作系统选择安装方式：
- **Windows**: `pip install rdkit`
- **Linux/Mac**: `conda install -c conda-forge rdkit`

## 数据集准备

### 手动下载

您可以从以下来源获取数据集：

1. 从 Zenodo 下载：https://zenodo.org/record/13868088
2. 或从 GitHub 下载：https://github.com/IMI-COMBINE/broad_spectrum_prediction
3. 解压文件并将 `combined_bioassay_data.tsv` 放置在 `data/processed/` 目录下

确保数据集文件 `combined_bioassay_data.tsv` 已放置在 `data/processed/` 目录下。

## 配置调整

项目的所有配置参数都在 `config.py` 文件中，您可以根据需要调整以下关键参数：

```python
# 使用1000个样本进行快速测试（可选）
DATASET_CONFIG['sample_size'] = 1000

# 调整指纹位数（可选，影响性能和速度）
FINGERPRINT_CONFIG['n_bits'] = 1024

# 调整决策树数量（可选，影响性能和速度）
MODEL_CONFIG['n_estimators'] = 50
```

## 快速运行

在项目根目录下运行主脚本：

```bash
python antimicrobial_classification.py
```

## 结果查看

### 控制台输出

运行过程中，控制台会显示以下关键信息：
- 配置摘要
- 数据集信息和类分布
- 指纹生成进度
- SMOTE增强结果
- 模型性能指标（Cohen's Kappa Score、准确率）
- 分类报告
- 混淆矩阵
- 重要特征排名

### 结果文件

运行完成后，结果将保存在 `results/` 目录下，包括：
- 分类报告（文本文件）
- 混淆矩阵（numpy文件）
- 指标摘要（CSV文件）

### 模型文件

训练好的模型将保存在 `models/` 目录下，文件名为 `antimicrobial_model.pkl`，可用于后续预测。

### 日志文件

详细的运行日志将保存在 `logs/` 目录下，可用于调试和问题排查。

## 常见问题

### 1. 数据集文件未找到

**错误信息**：`ERROR: Dataset file not found!`

**解决方案**：
- 确保已从正确来源下载数据集：
  - GitHub: https://github.com/IMI-COMBINE/broad_spectrum_prediction
  - Zenodo: https://zenodo.org/record/13868088
- 检查数据集文件路径是否正确：`data/processed/combined_bioassay_data.tsv`

### 2. RDKit 导入错误

**错误信息**：`ImportError: No module named rdkit`

**解决方案**：
- 确保已正确安装 RDKit
- 尝试使用 conda 安装：`conda install -c conda-forge rdkit`

### 3. 内存不足错误

**解决方案**：
- 在 `config.py` 中减小 `sample_size` 参数
- 减小 `FINGERPRINT_CONFIG['n_bits']` 值
- 减小 `MODEL_CONFIG['n_estimators']` 值

### 4. SMOTE 应用错误

**解决方案**：
- 脚本会自动跳过 SMOTE 继续运行
- 您可以在 `config.py` 中设置 `SMOTE_CONFIG['apply_smote'] = False` 禁用 SMOTE

## 下一步

- 查看完整的 `README.md` 文件了解更多项目详情
- 调整 `config.py` 中的参数以优化模型性能
- 尝试使用不同的分子指纹或模型类型
- 探索 `results/` 目录中的详细结果

祝您使用愉快！