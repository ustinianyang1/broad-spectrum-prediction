# 抗菌药物分类模型

本项目基于论文《Predicting Antimicrobial Class Specificity》中的方法，使用分子指纹训练随机森林分类器，将化合物分类为不同的病原体目标（革兰氏阳性菌、革兰氏阴性菌、真菌、抗酸菌、无活性）。

## 项目概述

该项目使用SMOTE（过采样）技术来提高模型性能，主要功能包括：
- 基于分子指纹的抗菌药物分类
- 数据不平衡处理（SMOTE）
- 模型训练和评估
- 结果保存和可视化

## 数据集

数据集包含化合物的SMILES字符串和对应的活性/病原体标签，可从以下来源获取：
- GitHub: https://github.com/IMI-COMBINE/broad_spectrum_prediction
- Zenodo: https://zenodo.org/record/13868088

主要数据集文件位于 `data/processed/combined_bioassay_data.tsv`，包含：
- 分子结构的SMILES字符串
- 活性/病原体标签（革兰氏阳性菌、革兰氏阴性菌、真菌、抗酸菌、无活性）

## 安装

### 环境要求
- Python 3.7 或更高版本
- pip 包管理器

### 安装依赖

```bash
pip install pandas numpy rdkit scikit-learn imbalanced-learn
```

RDKit 安装：
- **Windows**: `pip install rdkit`
- **Linux/Mac**: `conda install -c conda-forge rdkit`

## 配置

项目使用集中式配置系统，所有参数存储在 `config.py` 文件中，可根据需要调整。核心配置参数包括：

| 类别         | 参数           | 描述                     | 默认值                                      |
| ------------ | -------------- | ------------------------ | ------------------------------------------- |
| **数据集**   | `file_path`    | 数据集文件路径           | `data/processed/combined_bioassay_data.tsv` |
| **数据集**   | `sample_size`  | 样本数量（None表示全部） | `None`                                      |
| **指纹生成** | `n_bits`       | 指纹位数                 | `2048`                                      |
| **模型**     | `n_estimators` | 决策树数量               | `100`                                       |
| **模型**     | `n_jobs`       | 并行工作数               | `-1`（使用所有核心）                        |
| **分割**     | `test_size`    | 测试集比例               | `0.2`                                       |
| **SMOTE**    | `apply_smote`  | 是否应用SMOTE            | `True`                                      |

## 使用方法

### 步骤1: 准备数据集

确保数据集文件 `combined_bioassay_data.tsv` 已放置在 `data/processed/` 目录下。您可以从以下来源获取数据集：
- GitHub: https://github.com/IMI-COMBINE/broad_spectrum_prediction
- Zenodo: https://zenodo.org/record/13868088

### 步骤2: 调整配置（可选）

编辑 `config.py` 文件以调整参数，例如：
```python
# 使用1000个样本进行快速测试
DATASET_CONFIG = {
    'sample_size': 1000
}
```

### 步骤3: 运行脚本

```bash
python antimicrobial_classification.py
```

## 工作流程

1. **数据加载**: 加载并验证数据集
2. **数据预处理**: 清理数据，编码标签
3. **特征工程**: 生成分子指纹，处理SMILES解析失败
4. **数据分割**: 80/20 训练/测试集分割
5. **不平衡处理**: 对训练集应用SMOTE
6. **模型训练**: 训练随机森林分类器
7. **模型评估**: 计算指标并生成报告

## 预期输出

- 配置摘要
- 数据集信息和类分布
- 指纹生成统计和SMILES解析失败警告
- SMOTE增强统计
- 模型性能指标（Cohen's Kappa Score、准确率）
- 详细的分类报告
- 混淆矩阵
- 重要特征排名
- 性能改进建议

## 文件结构

```
broad-spectrum-prediction/
├── antimicrobial_classification.py    # 主分类脚本
├── config.py                           # 配置文件
├── utils.py                            # 工具函数
├── README.md                           # 说明文档
├── QUICKSTART.md                       # 快速入门指南
├── data/                               # 数据集目录
│   └── processed/
│       └── combined_bioassay_data.tsv  # 主要数据集文件
├── models/                             # 保存的模型
├── results/                            # 生成的结果
└── logs/                               # 日志文件
```

## 模型性能

论文报告的最佳模型性能：
- 模型：带有MHFP6指纹的随机森林
- 准确率：75.9%
- Cohen's Kappa Score：0.68

## 许可证

本项目遵循原仓库的许可证：https://github.com/IMI-COMBINE/broad_spectrum_prediction

## 引用

如果使用本代码或原始数据集，请引用相关论文：
```
[Add proper citation when available]
```
