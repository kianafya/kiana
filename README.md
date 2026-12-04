# Pedal Bikeshare 需求预测与拖车调度决策（双分支 1D-CNN）

本项目针对 **Pedal Bikeshare** 共享单车案例（366 天完整年度数据），使用 **PyTorch 双分支一维卷积神经网络（1D-CNN）** 解决单车需求预测与不对称成本下的拖车雇佣决策问题。

## 项目文件说明

| 文件 | 说明 |
| :--- | :--- |
| `Pedal_Bikeshare_要求.pdf` | 原始案例背景与 6 道作业要求 PDF |
| `pedal_bikeshare_data.csv` | 366 天完整年度共享单车需求与天气数据 |
| `Pedal_Bikeshare_1DCNN.ipynb` | Jupyter Notebook 完整实现（逐行中文注释 + 已运行保存的全部表格与高清图表） |
| `train_bikeshare_cnn.py` | Spyder 专用 Python 脚本（逐行中文注释 + 运行自动绘图） |
| `问题解答与1DCNN实验总结.md` | 6 道题完整解答、双分支 1D-CNN 建模思路与详细分析 |

## 模型思路概览

1. **双分支 1D-CNN 架构**：
   - **左路（1D-CNN 时序卷积分支）**：输入过去 7 天（$t-7 \sim t-1$）的多变量历史序列（天气、日历及历史真实需求量，形状 `14 × 7`），提取短期需求惯性与天气演变趋势；
   - **右路（当日天气预报分支）**：输入第 $t$ 天当天的天气预报与日历特征（13 维，绝不含当天 `count`，零信息泄露），直接捕捉当日突发恶劣天气；
   - **融合预测头**：拼接两路特征输出高需求概率或每日需求量，配合 `BatchNorm1d`、`AdaptiveAvgPool1d`、`Dropout` 与 `AdamW` 权重衰减防止小样本过拟合。
2. **零泄露验证策略**：采用 **14 天季节分块 5 折交叉验证 + 7 天 Embargo 隔离带**，既覆盖春、夏、秋、冬四季，又杜绝滑动窗口重叠泄露。
3. **代价敏感决策**：针对“漏雇拖车（FN）导致客户流失代价高于误雇拖车（FP）”的业务特征，对比了理论最优概率阈值 $t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$ 与非对称分位数损失（Pinball Loss）。

## 5 折交叉验证实测结果

- 二分类双分支 1D-CNN **`ROC-AUC = 0.9287`**（有效预测日：359 天，示例成本 $C_{\text{FP}} = 500$，$C_{\text{FN}} = 2000$）

| 方案 | 准确率 (Acc) | 高需求召回率 (Recall) | TP | FP (误雇) | FN (漏雇) | TN | 全年总业务成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 分类 1D-CNN（默认阈值 0.50） | 87.74% | 87.71% | 157 | 22 | 22 | 158 | 55,000 |
| **分类 1D-CNN（成本最优阈值 0.20）** | 81.34% | **96.09%** | 172 | 60 | **7** | 120 | **44,000（最优）** |
| MSE 回归 1D-CNN（阈值 6000） | 78.27% | 65.92% | 118 | 17 | 61 | 163 | 130,500 |
| **Pinball 分位数回归 1D-CNN（阈值 6000）** | 82.73% | **94.41%** | 169 | 52 | **10** | 128 | **46,000** |

## 快速运行

```bash
# 安装依赖（Anaconda 环境一般已自带 numpy/pandas/scikit-learn/matplotlib/jupyter）
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 方式一：在 Jupyter Notebook 中打开查看与运行
jupyter notebook

# 方式二：直接运行 Python 脚本（或用 Spyder 打开按 F5）
python train_bikeshare_cnn.py
```
