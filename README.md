# Pedal Bikeshare

用共享单车的历史租赁量、天气和日历数据预测高需求日，并比较拖车雇佣策略。项目提供可复跑的 Python 脚本、Notebook 和逐日评估结果。每日租赁次数超过 6,000 是高需求的代理标签。

## 快速运行

建议使用 Python 3.12。以下命令在仓库目录运行。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_bikeshare_cnn.py --no-show
```

Windows 可用 `py -3.12 -m venv .venv` 创建环境，并在 PowerShell 中用 `.venv\Scripts\Activate.ps1` 激活。脚本会从其所在目录读取默认 CSV，可用 `--data` 指定同字段数据，用 `--output-dir` 指定结果根目录。去掉 `--no-show` 可查看图窗。

每次运行会在 `outputs/run-*` 下生成一套文件。

| 文件 | 内容 |
| --- | --- |
| `predictions.csv` | 真实日编号、各模型分数、雇车决策和逐日错判成本 |
| `metrics.csv` | 策略级成本、误雇和漏雇计数、预测质量指标 |
| `experiments.png` | 策略成本和需求预测曲线 |

在同一环境安装 notebook 后，用 `python -m notebook` 打开 [实验 Notebook](Pedal_Bikeshare_1DCNN.ipynb) 并运行全部单元格。Notebook 和命令行调用同一个训练模块。回归测试用 `python -m unittest discover -s tests -v` 执行。

## 模型和评估

- **输入。** 历史分支用前七天的租赁量、实测天气和日历，当日分支只用当日日历。测试假定前一天的统计在当天决策前可用。
- **时间切分。** 前 112 天用于积累历史，日编号 113–366 分为五个连续测试段。每段在开始前训练和拟合标准化器，网络固定训练 120 轮。
- **比较方法。** 双分支 1D-CNN 分别用二元交叉熵、MSE 和 Pinball 损失训练，通过 AdamW 施加解耦权重衰减。七日基线在最近七天至少两天超过 6,000 时雇车。
- **成本。** 误雇计 500，漏雇计 2,000。分类阈值比较 0.50 和 0.20。0.20 是给定成本与校准概率时的理论阈值。结果汇总还包含 AUC、Brier 分数和 Pinball 分位数覆盖率。

## 参考结果

macOS ARM 单线程 CPU、Python 3.12.16、PyTorch 2.15.0、随机种子 42。所有策略使用同一批 254 个测试日。

| 方案 | 误雇 | 漏雇 | 示例错判成本 |
| --- | ---: | ---: | ---: |
| 七日历史基线 | 57 | 4 | 36,500 |
| 分类 CNN，阈值 0.50 | 45 | 37 | 96,500 |
| 分类 CNN，阈值 0.20 | 62 | 19 | 69,000 |
| MSE 回归 CNN | 33 | 23 | 62,500 |
| Pinball 回归 CNN | 62 | 3 | 37,000 |

分类 CNN 的合并 AUC 为 0.7250，Pinball 分位数覆盖率为 87.40%。七日基线在这次复跑的成本最低。结果衡量这一时期、给定阈值和示例成本下的错判损失。

## 数据来源

[随附 CSV](pedal_bikeshare_data.csv) 使用 Hadi Fanaee-T 的 Bike Sharing 日表中 2012 年的 366 条记录。选取实验所需字段，将 instant 重编号为 1–366，将 cnt 改名为 count，并沿用源数据的天气字段单位。[UCI 数据集与许可](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) · [数据 DOI](https://doi.org/10.24432/C5W894) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
