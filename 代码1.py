"""
Pedal Bikeshare 需求预测与拖车调度决策 —— 修正版双分支 1D-CNN 与严格时间滚动验证（代码1）

针对上一版复测与代码审查发现的全部问题进行了系统修复：
1. [核心评估升级] 严格按时间顺序滚动评估（Expanding-Window Rolling Evaluation）：
   - 前 112 天作为初始历史，余下 254 天切分为 5 个连续测试段，每段仅使用该段之前的历史数据标准化与训练；
   - 默认主设定为“严格事前预测”（测试当日仅用日历特征 + 截至前一日的历史租赁量与天气），
     并额外提供“加入当日实测天气”对照实验，量化事后天气信息带来的优势；
   - 多随机种子（默认 42 / 7 / 123）重复测试，检验排名稳定性，不再依赖单个种子结论；
   - 纳入 3 个可复现基线：每天都雇、过去 7 天至少 2 天超阈值就雇、逻辑回归；
   - 逐日保存预测分数、雇车决策与假设错判成本到 CSV，并输出分测试段（Segment 1~5）成本明细。
2. [P2 修复] 零训练批次硬校验：每段训练前校验样本数与批次数，训练后校验优化器更新次数 > 0，绝不允许未训练模型进入评分。
3. [P2 修复] 严格输入校验：检查必填列、缺失/非有限值、日期 instant 唯一且严格连续（相邻差值为 1）、count 非负。
4. [P2 修复] 单类与短数据保护：检查窗口非空、固定 confusion_matrix(labels=[0, 1])、单类时明确提示 ROC-AUC 无法计算。
5. [P2 修复] 概率校准检验与严谨表述：计算 Brier Score 与概率分箱实际正例率；所有金额均标明为“基于假设成本的评估日错判损失”，
   区分“理论成本阈值（假设校准良好）”与实测表现。
6. [P3 修复] 严格校验 mode 参数、修正图表横轴为真实 1-based instant、消除硬编码折数/阈值、准确标注 AdamW 解耦权重衰减。
"""

import os                                        # 文件路径检查与目录操作
import random                                    # Python 内置随机数模块
import warnings                                  # 控制冗余警告输出
import numpy as np                               # 数值数组计算库
import pandas as pd                              # 表格数据处理库
import torch                                     # PyTorch 深度学习框架
import torch.nn as nn                            # 神经网络层与损失函数
from torch.utils.data import Dataset, DataLoader  # 数据封装与批量加载器
from sklearn.preprocessing import StandardScaler  # 特征标准化工具（均值 0、方差 1）
from sklearn.linear_model import LogisticRegression  # 逻辑回归基线模型
from sklearn.metrics import (                    # 评估指标模块
    accuracy_score,                              # 分类准确率
    brier_score_loss,                            # Brier 概率校准评分（越低越准）
    confusion_matrix,                            # 混淆矩阵（将固定 labels=[0, 1]）
    mean_absolute_error,                         # 回归平均绝对误差 MAE
    mean_squared_error,                          # 回归均方误差 MSE
    roc_auc_score,                               # ROC-AUC 排序区分度
)

# ==========================================
# 1. 全局配置与超参数
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # 当前脚本所在目录
DATA_PATH = (
    os.path.join(SCRIPT_DIR, "pedal_bikeshare_data.csv")
    if os.path.exists(os.path.join(SCRIPT_DIR, "pedal_bikeshare_data.csv"))
    else r"E:\自行车\pedal_bikeshare_data.csv"
)                                                # 自动定位数据集路径
DAILY_LOG_PATH = os.path.join(SCRIPT_DIR, "代码1_逐日预测与错判成本明细.csv")  # 逐日明细输出文件
PLOT_SAVE_PATH = os.path.join(SCRIPT_DIR, "代码1_滚动验证对比图.png")         # 结果图表保存路径

WINDOW_SIZE = 7                                  # 历史滑动窗口天数：用 t-7 ~ t-1 预测第 t 天
INITIAL_HISTORY_DAYS = 112                       # 滚动验证初始历史天数（前 112 天，instant 1~112）
N_ROLLING_SEGMENTS = 5                           # 余下 254 天切分为 5 个连续时间测试段
DEMAND_THRESHOLD = 6000                          # 案例提供的经验高需求阈值（超过时拖车高频使用）
RULE_MIN_HIGH_DAYS = 2                           # 七日规则基线：过去 7 天至少有 2 天超阈值就雇车

# 假设错判成本（注：原题未给出真实财务单价，以下为假设成本，所有金额均为按此假设计算的错判损失）
C_FP = 500.0                                     # 假设单次误雇成本（False Positive）
C_FN = 2000.0                                    # 假设单次漏雇成本（False Negative）
THEORETICAL_THRESHOLD = C_FP / (C_FP + C_FN)     # 理论成本阈值 t*（仅当预测概率良好校准时最优）

# 神经网络训练超参数（多随机种子评估稳定性）
SEEDS = [42, 7, 123]                             # 用于稳定性复测的随机种子列表
BATCH_SIZE = 32                                  # 批大小
EPOCHS = 120                                     # 每段固定训练轮数（使用固定轮数，不偷看测试段挑最优 epoch）
LR = 1.5e-3                                      # AdamW 初始学习率
WEIGHT_DECAY = 1e-2                              # AdamW 解耦权重衰减（Decoupled Weight Decay，非损失内显式 L2 项）

REQUIRED_COLUMNS = [                             # 数据集必须包含的列名
    "instant", "season", "mnth", "holiday", "weekday",
    "workingday", "weathersit", "temp", "hum", "windspeed", "count",
]
VALID_MODES = ("classification", "regression_mse", "regression_pinball")  # 合法的 CNN 训练模式


def set_seed(seed: int):
    """固定所有随机源，提高同平台下的可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. 严格数据校验与特征工程（修复 P2 #2）
# ==========================================
def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    严格校验输入数据：
      1. 必填列齐全；
      2. 必填列无缺失值 (NaN) 且全部为有限数值；
      3. instant 为整数、唯一、且排序后严格连续（相邻差值为 1，无日期断档）；
      4. count >= 0 且 weathersit 取值合法。
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"数据缺少必需列: {missing_cols}")

    work_df = df.copy()

    # 校验必填列为有效数值且无缺失/无穷值（防止缺失 count 静默变成负例 0）
    for col in REQUIRED_COLUMNS:
        numeric_col = pd.to_numeric(work_df[col], errors="coerce")
        bad_mask = numeric_col.isna() | (~np.isfinite(numeric_col))
        if bad_mask.any():
            bad_rows = work_df.index[bad_mask].tolist()[:10]
            raise ValueError(
                f"列 '{col}' 存在 {int(bad_mask.sum())} 个缺失或无效数值（示例行索引: {bad_rows}），"
                "已中止以防缺失需求被误判为负例。"
            )
        work_df[col] = numeric_col

    # 校验 instant 为整数、无重复且严格连续（相邻差值必须为 1）
    if not np.all(np.isclose(work_df["instant"], np.round(work_df["instant"]))):
        raise ValueError("列 'instant' 包含非整数值，无法作为连续日期索引。")
    work_df["instant"] = work_df["instant"].round().astype(np.int64)

    if work_df["instant"].duplicated().any():
        dup_vals = work_df.loc[work_df["instant"].duplicated(), "instant"].tolist()[:10]
        raise ValueError(f"列 'instant' 存在重复日期编号（示例: {dup_vals}）。")

    work_df = work_df.sort_values("instant").reset_index(drop=True)
    diffs = np.diff(work_df["instant"].values)
    if len(diffs) > 0 and not np.all(diffs == 1):
        gap_pos = np.where(diffs != 1)[0]
        gap_desc = [
            f"{work_df['instant'].iloc[p]}->{work_df['instant'].iloc[p + 1]}"
            for p in gap_pos[:5]
        ]
        raise ValueError(
            f"列 'instant' 存在日期断档（非连续历史），示例断档位置: {gap_desc}。"
            "已中止以防把不连续日期误当作连续窗口。"
        )

    # 校验 count 非负与天气编码范围
    if (work_df["count"] < 0).any():
        raise ValueError("列 'count' 存在负数，不符合单车租赁次数定义。")
    if not work_df["weathersit"].isin([1, 2, 3, 4]).all():
        bad_w = sorted(work_df.loc[~work_df["weathersit"].isin([1, 2, 3, 4]), "weathersit"].unique().tolist())
        raise ValueError(f"列 'weathersit' 包含非法编码: {bad_w}（合法值为 1/2/3/4）。")

    return work_df


def engineer_features(df: pd.DataFrame):
    """构造周期特征、天气独热编码与温度二次项，并区分严格事前日历特征与事后天气特征"""
    work_df = validate_dataframe(df)

    # 周期特征 sin/cos 编码：保留 12 月与 1 月、周日与周一的相邻性
    work_df["mnth_sin"] = np.sin(2 * np.pi * work_df["mnth"] / 12.0)
    work_df["mnth_cos"] = np.cos(2 * np.pi * work_df["mnth"] / 12.0)
    work_df["weekday_sin"] = np.sin(2 * np.pi * work_df["weekday"] / 7.0)
    work_df["weekday_cos"] = np.cos(2 * np.pi * work_df["weekday"] / 7.0)

    # 天气状况 One-Hot 编码
    work_df["weather_1"] = (work_df["weathersit"] == 1).astype(np.float32)
    work_df["weather_2"] = (work_df["weathersit"] == 2).astype(np.float32)
    work_df["weather_3"] = (work_df["weathersit"] == 3).astype(np.float32)
    work_df["weather_4"] = (work_df["weathersit"] == 4).astype(np.float32)

    # 温度二次项（捕捉过冷/过热需求下降的非线性关系）
    work_df["temp_sq"] = work_df["temp"] ** 2

    # 1) 严格事前当日已知特征（仅日历特征，绝不使用测试当日事后实测天气）
    calendar_today_cols = [
        "holiday", "workingday",
        "mnth_sin", "mnth_cos",
        "weekday_sin", "weekday_cos",
    ]

    # 2) 当日全天实测天气特征（仅用于事后天气对照实验，量化事后天气带来的额外优势）
    weather_cols = [
        "temp", "temp_sq", "hum", "windspeed",
        "weather_1", "weather_2", "weather_3", "weather_4",
    ]

    # 3) 历史窗口特征（截至前一天 t-1 的天气、日历与真实租赁量 count 均已发生且已知）
    seq_cols = calendar_today_cols + weather_cols + ["count"]

    return work_df, calendar_today_cols, calendar_today_cols + weather_cols, seq_cols


def build_samples(
    df: pd.DataFrame,
    today_cols: list,
    seq_cols: list,
    window_size: int,
    demand_threshold: float,
):
    """
    按滑动窗口构造样本（修复 P2 #3：短数据空窗口显式报错；修复 P3 #5：保存真实 1-based instant）：
      - X_seq[i]  : 过去 window_size 天 (t-window_size ~ t-1) 的历史序列
      - X_today[i]: 第 t 天允许使用的当日特征（严格事前为日历；对照实验加实测天气）
      - y_reg[i]  : 第 t 天的真实租赁量 count
      - y_cls[i]  : 第 t 天是否超过 demand_threshold
      - instants[i]: 第 t 天的真实 1-based instant 编号
    """
    if window_size < 1:
        raise ValueError(f"WINDOW_SIZE 必须 >= 1，当前为 {window_size}。")
    if len(df) <= window_size:
        raise ValueError(
            f"数据总行数 ({len(df)}) 不足以构造长度为 {window_size} 的历史窗口"
            f"（至少需要 {window_size + 1} 行）。"
        )

    seq_mat = df[seq_cols].values.astype(np.float32)
    today_mat = df[today_cols].values.astype(np.float32)
    counts = df["count"].values.astype(np.float32)
    instant_vals = df["instant"].values.astype(np.int64)

    X_seq, X_today, y_reg, y_cls, instants, prev_high_counts = [], [], [], [], [], []
    for t in range(window_size, len(df)):
        hist_counts = counts[t - window_size : t]           # 过去 window_size 天真实租赁量
        X_seq.append(seq_mat[t - window_size : t])          # 过去 window_size 天多变量历史序列
        X_today.append(today_mat[t])                        # 第 t 天当日可用特征
        y_reg.append(counts[t])                             # 目标日真实租赁量
        y_cls.append(1.0 if counts[t] > demand_threshold else 0.0)  # 二分类标签
        instants.append(instant_vals[t])                    # 真实 1-based 日期编号 instant
        prev_high_counts.append(int(np.sum(hist_counts > demand_threshold)))  # 过去窗口超阈值天数

    return {
        "X_seq": np.array(X_seq, dtype=np.float32),
        "X_today": np.array(X_today, dtype=np.float32),
        "y_reg": np.array(y_reg, dtype=np.float32),
        "y_cls": np.array(y_cls, dtype=np.float32),
        "instants": np.array(instants, dtype=np.int64),
        "prev_high_counts": np.array(prev_high_counts, dtype=np.int64),
    }


def make_rolling_segments(instants: np.ndarray, initial_history_days: int, n_segments: int):
    """
    构建严格按时间顺序的滚动切分（Expanding Window）：
      - 初始历史：instant <= initial_history_days（如 1~112）
      - 测试范围：instant > initial_history_days（如 113~366，共 254 天），均匀切分为 n_segments 个连续段
      - 第 k 段测试时，仅使用 instant < 该段首个测试日 的样本作为训练集
    """
    if n_segments < 1:
        raise ValueError(f"N_ROLLING_SEGMENTS 必须 >= 1，当前为 {n_segments}。")

    eval_indices = np.where(instants > initial_history_days)[0]
    if len(eval_indices) < n_segments:
        raise ValueError(
            f"初始历史 {initial_history_days} 天之后仅剩 {len(eval_indices)} 个可评估样本，"
            f"不足以切分为 {n_segments} 个连续测试段。"
        )

    segment_splits = np.array_split(eval_indices, n_segments)
    folds = []
    for seg_id, val_idx in enumerate(segment_splits, start=1):
        first_val_instant = int(instants[val_idx[0]])
        train_idx = np.where(instants < first_val_instant)[0]
        if len(train_idx) < 2:
            raise ValueError(
                f"第 {seg_id} 测试段（起始 instant={first_val_instant}）仅有 {len(train_idx)} 条训练样本，"
                "不足以训练带 BatchNorm 的 1D-CNN（至少需要 2 条）。"
            )
        if len(val_idx) == 0:
            raise ValueError(f"第 {seg_id} 测试段验证样本为空。")
        folds.append((seg_id, train_idx, val_idx))

    return folds


class BikeshareDualDataset(Dataset):
    """PyTorch 数据集包装类"""
    def __init__(self, X_seq, X_today, y):
        # PyTorch Conv1d 要求形状为 (Batch, Channels, Length)
        self.X_seq = torch.tensor(np.transpose(X_seq, (0, 2, 1)), dtype=torch.float32)
        self.X_today = torch.tensor(X_today, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_seq[idx], self.X_today[idx], self.y[idx]


# ==========================================
# 3. 双分支 1D-CNN 网络与非对称损失函数
# ==========================================
class DualBranchBikeshareCNN(nn.Module):
    def __init__(self, seq_channels: int, today_dim: int):
        super().__init__()
        # 分支 1：1D-CNN 提取过去 7 天（截至 t-1）的天气与租赁量演变趋势
        self.cnn_branch = nn.Sequential(
            nn.Conv1d(in_channels=seq_channels, out_channels=24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(in_channels=24, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        # 分支 2：编码第 t 天当日允许使用的特征（严格事前为日历；对照实验含实测天气）
        self.today_branch = nn.Sequential(
            nn.Linear(today_dim, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        # 融合预测头
        self.head = nn.Sequential(
            nn.Linear(32 + 24, 24),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq, x_today):
        h_seq = self.cnn_branch(x_seq)
        h_today = self.today_branch(x_today)
        fused = torch.cat([h_seq, h_today], dim=1)
        return self.head(fused).squeeze(-1)


class PinballLoss(nn.Module):
    """非对称分位数损失（Pinball Loss）：对低估高需求施加更大惩罚"""
    def __init__(self, quantile: float):
        super().__init__()
        if not (0.0 < quantile < 1.0):
            raise ValueError(f"分位数 quantile 必须在 (0, 1) 之间，当前为 {quantile}。")
        self.q = quantile

    def forward(self, y_pred, y_true):
        err = y_true - y_pred
        return torch.mean(torch.maximum(self.q * err, (self.q - 1.0) * err))


# ==========================================
# 4. 标准化、安全指标与概率校准检验（修复 P2 #1, #3, #4 & P3 #5）
# ==========================================
def standardize_fold(X_seq_tr, X_today_tr, X_seq_va, X_today_va):
    """仅用当前训练段拟合标准化器，再变换训练集与测试段"""
    n_tr, L, C_seq = X_seq_tr.shape
    n_va = X_seq_va.shape[0]

    seq_scaler = StandardScaler()
    X_seq_tr_s = seq_scaler.fit_transform(X_seq_tr.reshape(-1, C_seq)).reshape(n_tr, L, C_seq)
    X_seq_va_s = seq_scaler.transform(X_seq_va.reshape(-1, C_seq)).reshape(n_va, L, C_seq)

    today_scaler = StandardScaler()
    X_today_tr_s = today_scaler.fit_transform(X_today_tr)
    X_today_va_s = today_scaler.transform(X_today_va)

    return X_seq_tr_s, X_today_tr_s, X_seq_va_s, X_today_va_s


def build_checked_train_loader(X_seq_tr, X_today_tr, y_tr, batch_size: int) -> DataLoader:
    """
    构造训练集 DataLoader 并强制校验批次数 > 0（修复 P2 #1）：
      - 若训练样本数 < 2，直接报错（BatchNorm1d 无法在单样本上训练）；
      - 若有效批大小导致最后一个 batch 余 1，则丢弃最后 1 条样本，并断言剩余批次数 >= 1。
    """
    n_samples = len(y_tr)
    if n_samples < 2:
        raise ValueError(
            f"训练样本不足（仅 {n_samples} 条），无法形成有效训练批次（至少需要 2 条）。"
        )

    eff_bs = min(batch_size, n_samples)
    drop_last = (n_samples % eff_bs == 1)
    loader = DataLoader(
        BikeshareDualDataset(X_seq_tr, X_today_tr, y_tr),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=drop_last,
    )
    if len(loader) == 0:
        raise ValueError(
            f"训练 DataLoader 批次数为 0（样本数={n_samples}, batch_size={batch_size}），"
            "已中止以防止 0 次优化器更新的模型进入评分。"
        )
    return loader


def safe_roc_auc(y_true_bin, y_scores):
    """安全计算 ROC-AUC：若真实标签仅含单一类别，明确返回 None 而非静默 NaN"""
    unique_classes = np.unique(y_true_bin)
    if len(unique_classes) < 2:
        return None
    return float(roc_auc_score(y_true_bin, y_scores))


def compute_decision_metrics(y_true_bin, y_pred_bin, c_fp: float = C_FP, c_fn: float = C_FN):
    """固定 labels=[0, 1] 计算混淆矩阵与假设错判损失（修复 P2 #3 单类解包崩溃）"""
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true_bin, y_pred_bin))
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    assumed_cost = float(fp * c_fp + fn * c_fn)
    return {
        "n_days": int(len(y_true_bin)),
        "acc": acc,
        "recall": recall,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "assumed_cost": assumed_cost,
    }


def evaluate_calibration(y_true_bin, probs, title: str):
    """
    检验分类概率校准质量（修复 P2 #4）：
      - 输出 Brier Score（越接近 0 表示概率校准越准）；
      - 按概率区间分箱对比“平均预测概率”与“实际高需求比例”，重点检查理论阈值 0.20 附近的 [0.10, 0.30) 区间。
    """
    brier = float(brier_score_loss(y_true_bin, probs))
    bins = [(0.0, 0.10), (0.10, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 1.01)]
    print(f"\n[概率校准检验 - {title}] Brier Score = {brier:.4f}")
    print(f"  {'概率区间':<12} | {'天数':>4} | {'平均预测概率':>12} | {'实际高需求占比':>14} | {'实际高需求天数':>12}")
    print("  " + "-" * 66)
    for lo, hi in bins:
        mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        hi_label = 1.0 if hi > 1.0 else hi
        if cnt == 0:
            print(f"  [{lo:.2f}, {hi_label:.2f})  | {cnt:>4} | {'—':>12} | {'—':>14} | {'0':>12}")
        else:
            mean_p = float(probs[mask].mean())
            emp_rate = float(y_true_bin[mask].mean())
            pos_cnt = int(y_true_bin[mask].sum())
            print(
                f"  [{lo:.2f}, {hi_label:.2f})  | {cnt:>4} | {mean_p:>11.1%} | {emp_rate:>13.1%} | {pos_cnt:>12}"
            )


def classify_error_label(y_true: int, y_pred: int) -> str:
    """将单日结果标注为 TP / FP / FN / TN"""
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 1:
        return "FP"
    if y_true == 1 and y_pred == 0:
        return "FN"
    return "TN"


def make_daily_records(
    samples: dict,
    folds: list,
    eval_mask: np.ndarray,
    seg_map: np.ndarray,
    scores: np.ndarray,
    decisions: np.ndarray,
    model_name: str,
    feature_setting: str,
    seed: int,
):
    """生成逐日预测明细记录，便于事后逐日和按测试段核对成本来源"""
    records = []
    for idx in np.where(eval_mask)[0]:
        yt = int(samples["y_cls"][idx])
        yp = int(decisions[idx])
        err_type = classify_error_label(yt, yp)
        day_cost = C_FP if err_type == "FP" else (C_FN if err_type == "FN" else 0.0)
        records.append({
            "instant": int(samples["instants"][idx]),
            "test_segment": int(seg_map[idx]),
            "feature_setting": feature_setting,
            "model": model_name,
            "seed": seed,
            "true_count": float(samples["y_reg"][idx]),
            "true_high": yt,
            "pred_score": float(scores[idx]),
            "hire_decision": yp,
            "error_type": err_type,
            "assumed_cost": float(day_cost),
        })
    return records


# ==========================================
# 5. 基线模型与滚动 1D-CNN 训练执行器
# ==========================================
def run_rolling_baselines(samples: dict, folds: list, feature_setting: str):
    """在同一滚动切分上运行 3 个可重复基线：每天都雇、七日规则、逻辑回归"""
    n_total = len(samples["y_cls"])
    eval_mask = np.zeros(n_total, dtype=bool)
    seg_map = np.zeros(n_total, dtype=np.int64)
    for seg_id, _, val_idx in folds:
        eval_mask[val_idx] = True
        seg_map[val_idx] = seg_id

    all_records = []
    summary_rows = []

    # --- 基线 1：每天都雇 ---
    scores_always = np.ones(n_total, dtype=np.float32)
    dec_always = np.ones(n_total, dtype=np.int64)
    m_always = compute_decision_metrics(samples["y_cls"][eval_mask], dec_always[eval_mask])
    summary_rows.append(("每天都雇", feature_setting, -1, None, m_always))
    all_records.extend(
        make_daily_records(samples, folds, eval_mask, seg_map, scores_always, dec_always, "每天都雇", feature_setting, -1)
    )

    # --- 基线 2：过去 WINDOW_SIZE 天至少 RULE_MIN_HIGH_DAYS 天超阈值就雇 ---
    rule_name = f"过去{WINDOW_SIZE}天至少{RULE_MIN_HIGH_DAYS}天超{DEMAND_THRESHOLD}就雇"
    scores_rule = samples["prev_high_counts"].astype(np.float32)
    dec_rule = (samples["prev_high_counts"] >= RULE_MIN_HIGH_DAYS).astype(np.int64)
    m_rule = compute_decision_metrics(samples["y_cls"][eval_mask], dec_rule[eval_mask])
    summary_rows.append((rule_name, feature_setting, -1, safe_roc_auc(samples["y_cls"][eval_mask], scores_rule[eval_mask]), m_rule))
    all_records.extend(
        make_daily_records(samples, folds, eval_mask, seg_map, scores_rule, dec_rule, rule_name, feature_setting, -1)
    )

    # --- 基线 3：逻辑回归（使用历史序列展平摘要 + 当日特征，按理论成本阈值 t* 决策） ---
    lr_probs = np.zeros(n_total, dtype=np.float32)
    for seg_id, train_idx, val_idx in folds:
        y_tr = samples["y_cls"][train_idx].astype(int)
        if len(np.unique(y_tr)) < 2:
            raise ValueError(f"逻辑回归在第 {seg_id} 测试段训练集仅含单一类别，无法拟合。")

        # 逻辑回归特征：过去 7 天各通道均值、最后一天（t-1）特征 + 当日允许特征
        X_tr_flat = np.hstack([
            samples["X_seq"][train_idx].mean(axis=1),
            samples["X_seq"][train_idx][:, -1, :],
            samples["X_today"][train_idx],
        ])
        X_va_flat = np.hstack([
            samples["X_seq"][val_idx].mean(axis=1),
            samples["X_seq"][val_idx][:, -1, :],
            samples["X_today"][val_idx],
        ])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_flat)
        X_va_s = scaler.transform(X_va_flat)

        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf.fit(X_tr_s, y_tr)
        lr_probs[val_idx] = clf.predict_proba(X_va_s)[:, 1]

    lr_dec = (lr_probs > THEORETICAL_THRESHOLD).astype(np.int64)
    lr_auc = safe_roc_auc(samples["y_cls"][eval_mask], lr_probs[eval_mask])
    lr_name = f"逻辑回归 (阈值 {THEORETICAL_THRESHOLD:.2f})"
    m_lr = compute_decision_metrics(samples["y_cls"][eval_mask], lr_dec[eval_mask])
    summary_rows.append((lr_name, feature_setting, -1, lr_auc, m_lr))
    all_records.extend(
        make_daily_records(samples, folds, eval_mask, seg_map, lr_probs, lr_dec, lr_name, feature_setting, -1)
    )

    return summary_rows, all_records, eval_mask, seg_map, lr_probs


def run_rolling_cnn(
    samples: dict,
    folds: list,
    mode: str,
    seed: int,
    feature_setting: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
):
    """
    严格按时间滚动训练并评估双分支 1D-CNN：
      - 严格校验 mode（修复 P3 #5：拼错 mode 直接报错）；
      - 固定训练 epochs 轮（绝不使用测试段来挑最优 epoch，彻底防止验证泄露）；
      - 每段记录真实优化器更新步数 optimizer_steps，强制要求 > 0（修复 P2 #1）。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"不支持的 mode='{mode}'，合法取值为: {VALID_MODES}")

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_total = len(samples["y_cls"])
    eval_mask = np.zeros(n_total, dtype=bool)
    seg_map = np.zeros(n_total, dtype=np.int64)
    oof_scores = np.zeros(n_total, dtype=np.float32)
    step_counts = []

    seq_channels = samples["X_seq"].shape[2]
    today_dim = samples["X_today"].shape[1]

    for seg_id, train_idx, val_idx in folds:
        eval_mask[val_idx] = True
        seg_map[val_idx] = seg_id

        X_seq_tr, X_today_tr, X_seq_va, X_today_va = standardize_fold(
            samples["X_seq"][train_idx],
            samples["X_today"][train_idx],
            samples["X_seq"][val_idx],
            samples["X_today"][val_idx],
        )

        if mode == "classification":
            y_tr = samples["y_cls"][train_idx]
            if len(np.unique(y_tr)) < 2:
                raise ValueError(
                    f"分类 CNN 在第 {seg_id} 测试段训练集仅含单一类别 ({np.unique(y_tr).tolist()})，无法有效学习决策边界。"
                )
            y_va = samples["y_cls"][val_idx]
            criterion = nn.BCEWithLogitsLoss()
            y_scale = 1.0
        elif mode == "regression_mse":
            y_scale = 1000.0
            y_tr = samples["y_reg"][train_idx] / y_scale
            y_va = samples["y_reg"][val_idx] / y_scale
            criterion = nn.MSELoss()
        elif mode == "regression_pinball":
            y_scale = 1000.0
            y_tr = samples["y_reg"][train_idx] / y_scale
            y_va = samples["y_reg"][val_idx] / y_scale
            criterion = PinballLoss(quantile=C_FN / (C_FP + C_FN))

        # 强制校验训练批次数 > 0
        train_loader = build_checked_train_loader(X_seq_tr, X_today_tr, y_tr, batch_size=batch_size)
        val_loader = DataLoader(
            BikeshareDualDataset(X_seq_va, X_today_va, y_va),
            batch_size=batch_size,
            shuffle=False,
        )

        model = DualBranchBikeshareCNN(seq_channels=seq_channels, today_dim=today_dim).to(device)
        # AdamW 采用解耦权重衰减（Decoupled Weight Decay）
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        optimizer_steps = 0
        for _ in range(epochs):
            model.train()
            for bx_seq, bx_today, by in train_loader:
                bx_seq, bx_today, by = bx_seq.to(device), bx_today.to(device), by.to(device)
                optimizer.zero_grad()
                out = model(bx_seq, bx_today)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                optimizer_steps += 1
            scheduler.step()

        # 硬校验：每段必须至少完成 1 次参数更新，杜绝未训练的随机权重混入评分
        if optimizer_steps == 0:
            raise RuntimeError(f"第 {seg_id} 测试段优化器更新次数为 0，模型未被训练！")
        step_counts.append(optimizer_steps)

        # 使用固定轮数训练完的模型对当前连续测试段进行前向推理
        model.eval()
        val_outs = []
        with torch.no_grad():
            for bx_seq, bx_today, _ in val_loader:
                bx_seq, bx_today = bx_seq.to(device), bx_today.to(device)
                val_outs.append(model(bx_seq, bx_today).cpu().numpy())
        raw_out = np.concatenate(val_outs)

        if mode == "classification":
            oof_scores[val_idx] = 1.0 / (1.0 + np.exp(-raw_out))
        else:
            oof_scores[val_idx] = raw_out * y_scale

    # 生成决策与指标
    if mode == "classification":
        decisions = (oof_scores > THEORETICAL_THRESHOLD).astype(np.int64)
        model_label = f"分类 CNN (理论阈值 {THEORETICAL_THRESHOLD:.2f})"
    elif mode == "regression_mse":
        decisions = (oof_scores > DEMAND_THRESHOLD).astype(np.int64)
        model_label = f"MSE CNN (阈值 {DEMAND_THRESHOLD})"
    else:
        decisions = (oof_scores > DEMAND_THRESHOLD).astype(np.int64)
        model_label = f"Pinball CNN (阈值 {DEMAND_THRESHOLD})"

    auc_val = safe_roc_auc(samples["y_cls"][eval_mask], oof_scores[eval_mask])
    metrics = compute_decision_metrics(samples["y_cls"][eval_mask], decisions[eval_mask])
    if mode != "classification":
        metrics["rmse"] = float(np.sqrt(mean_squared_error(samples["y_reg"][eval_mask], oof_scores[eval_mask])))
        metrics["mae"] = float(mean_absolute_error(samples["y_reg"][eval_mask], oof_scores[eval_mask]))
    metrics["optimizer_steps_per_segment"] = step_counts

    records = make_daily_records(
        samples, folds, eval_mask, seg_map, oof_scores, decisions, model_label, feature_setting, seed
    )
    return model_label, auc_val, metrics, oof_scores, decisions, records


# ==========================================
# 6. 可重复自动化边界自检（覆盖所有 P2/P3 问题）
# ==========================================
def run_unit_checks(raw_df: pd.DataFrame):
    """在主实验前自动验证 6 项边界防护逻辑是否生效"""
    print("=" * 88)
    print("【自动化边界自检】开始验证 6 项关键修复...")

    # 自检 1：缺失 count 必须报错，不能静默变成负例 0
    df_nan = raw_df.copy()
    df_nan.loc[df_nan.index[-1], "count"] = np.nan
    try:
        validate_dataframe(df_nan)
        raise AssertionError("自检 1 失败：缺失 count 未被拦截！")
    except ValueError:
        print("  [PASS 1/6] 缺失需求 (NaN count) 已被明确拦截，不会静默变成负例 0。")

    # 自检 2：删除 instant=4 断档日期必须报错
    df_gap = raw_df[raw_df["instant"] != 4].copy()
    try:
        validate_dataframe(df_gap)
        raise AssertionError("自检 2 失败：日期断档未被拦截！")
    except ValueError:
        print("  [PASS 2/6] 日期断档 (删除 instant=4) 已被明确拦截，不会拼成伪连续 7 天。")

    # 自检 3：仅 7 行短数据（空窗口）必须报错
    df_short, cal_cols, _, seq_cols = engineer_features(raw_df.head(7))
    try:
        build_samples(df_short, cal_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
        raise AssertionError("自检 3 失败：短数据空窗口未被拦截！")
    except ValueError:
        print("  [PASS 3/6] 短数据空窗口 (仅 7 行) 已被明确拦截。")

    # 自检 4：单类标签（threshold=10000 全为 0）时混淆矩阵不崩溃、AUC 明确返回 None
    df_full, cal_cols, _, seq_cols = engineer_features(raw_df)
    s_single = build_samples(df_full, cal_cols, seq_cols, WINDOW_SIZE, demand_threshold=10000)
    m_single = compute_decision_metrics(s_single["y_cls"], np.zeros_like(s_single["y_cls"]))
    auc_single = safe_roc_auc(s_single["y_cls"], np.zeros_like(s_single["y_cls"]))
    assert m_single["tn"] == len(s_single["y_cls"]) and auc_single is None
    print("  [PASS 4/6] 单类标签 (threshold=10000) 混淆矩阵解包正常且 ROC-AUC 明确提示不可计算。")

    # 自检 5：单样本训练集必须触发零训练批次保护
    dummy_seq = np.zeros((1, WINDOW_SIZE, len(seq_cols)), dtype=np.float32)
    dummy_today = np.zeros((1, len(cal_cols)), dtype=np.float32)
    dummy_y = np.array([1.0], dtype=np.float32)
    try:
        build_checked_train_loader(dummy_seq, dummy_today, dummy_y, batch_size=32)
        raise AssertionError("自检 5 失败：单样本零训练批次未被拦截！")
    except ValueError:
        print("  [PASS 5/6] 单样本训练集零批次保护生效，杜绝 0 次更新模型进入评分。")

    # 自检 6：拼错 mode 名称必须直接报错，不能掉进 Pinball 分支
    try:
        s_ok = build_samples(df_full, cal_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
        f_ok = make_rolling_segments(s_ok["instants"], INITIAL_HISTORY_DAYS, N_ROLLING_SEGMENTS)
        run_rolling_cnn(s_ok, f_ok, mode="wrong_mode_typo", seed=42, feature_setting="calendar_only", epochs=1)
        raise AssertionError("自检 6 失败：非法 mode 未被拦截！")
    except ValueError:
        print("  [PASS 6/6] 非法 mode 名称已被明确拦截。")

    print("所有 6 项边界自检全部通过！\n")


# ==========================================
# 7. 主流程：滚动复测 + 多随机种子 + 事后天气对照 + 逐日明细与图表
# ==========================================
def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"未找到数据文件：{DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH)

    # 第一步：运行全部边界自检
    run_unit_checks(raw_df)

    # 第二步：特征工程并构造严格事前数据集（测试当日仅日历特征）
    df, cal_today_cols, full_today_cols, seq_cols = engineer_features(raw_df)
    samples_strict = build_samples(df, cal_today_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
    folds_strict = make_rolling_segments(samples_strict["instants"], INITIAL_HISTORY_DAYS, N_ROLLING_SEGMENTS)

    eval_day_count = sum(len(v) for _, _, v in folds_strict)
    first_eval_instant = int(samples_strict["instants"][folds_strict[0][2][0]])
    last_eval_instant = int(samples_strict["instants"][folds_strict[-1][2][-1]])

    print("=" * 88)
    print(
        f"【严格时间滚动验证设置】数据共 {len(df)} 天 | 初始历史: instant 1~{INITIAL_HISTORY_DAYS} | "
        f"连续评估段: {N_ROLLING_SEGMENTS} 段 (instant {first_eval_instant}~{last_eval_instant}，共 {eval_day_count} 个评估日)"
    )
    print(
        f"高需求经验阈值: count > {DEMAND_THRESHOLD} | "
        f"假设错判成本: C_FP={C_FP:.0f}, C_FN={C_FN:.0f} | 理论成本阈值 t*={THEORETICAL_THRESHOLD:.2f}"
    )
    print("注：以下金额均为上述评估日内、基于假设成本计算的错判损失，并非真实财务运营成本。")
    print("=" * 88)

    all_daily_records = []

    # 第三步：运行 3 个基线（严格事前）
    base_rows, base_records, eval_mask, seg_map, lr_probs = run_rolling_baselines(
        samples_strict, folds_strict, feature_setting="strict_calendar_only"
    )
    all_daily_records.extend(base_records)

    # 第四步：在多个随机种子下运行 3 种 1D-CNN（严格事前）
    cnn_summary = {}  # model_label -> {seed: (auc, metrics)}
    seed42_cls_probs = None
    seed42_pinball_preds = None

    for mode in VALID_MODES:
        for seed in SEEDS:
            label, auc_val, metrics, scores, _, recs = run_rolling_cnn(
                samples_strict, folds_strict, mode=mode, seed=seed, feature_setting="strict_calendar_only"
            )
            cnn_summary.setdefault(label, {})[seed] = (auc_val, metrics)
            all_daily_records.extend(recs)
            if seed == 42 and mode == "classification":
                seed42_cls_probs = scores.copy()
            if seed == 42 and mode == "regression_pinball":
                seed42_pinball_preds = scores.copy()

    # 第五步：事后天气对照实验（种子 42，将测试当日全天实测天气加回分类 CNN，量化事后天气优势）
    samples_observed = build_samples(df, full_today_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
    folds_observed = make_rolling_segments(samples_observed["instants"], INITIAL_HISTORY_DAYS, N_ROLLING_SEGMENTS)
    obs_label, obs_auc, obs_metrics, _, _, obs_recs = run_rolling_cnn(
        samples_observed, folds_observed, mode="classification", seed=42, feature_setting="with_observed_weather"
    )
    all_daily_records.extend(obs_recs)

    # 打印总对比表（覆盖多随机种子稳定性）
    print(f"\n【严格事前滚动验证对比表（评估日: instant {first_eval_instant}~{last_eval_instant}，共 {eval_day_count} 天）】")
    header = (
        f"{'方案':<32} | {'种子42 FP/FN':>12} | {'种子42损失':>10} | "
        f"{'种子7损失':>10} | {'种子123损失':>10} | {'3种子均值±标准差':>18}"
    )
    print(header)
    print("-" * len(header))

    for name, _, _, _, m in base_rows:
        fp_fn = f"{m['fp']} / {m['fn']}"
        print(f"{name:<32} | {fp_fn:>12} | {m['assumed_cost']:>10,.0f} | {'—':>10} | {'—':>10} | {'确定性规则':>18}")

    for label, seed_dict in cnn_summary.items():
        m42 = seed_dict[42][1]
        c42 = m42["assumed_cost"]
        c7 = seed_dict[7][1]["assumed_cost"]
        c123 = seed_dict[123][1]["assumed_cost"]
        mean_c = np.mean([c42, c7, c123])
        std_c = np.std([c42, c7, c123])
        fp_fn = f"{m42['fp']} / {m42['fn']}"
        print(
            f"{label:<32} | {fp_fn:>12} | {c42:>10,.0f} | "
            f"{c7:>10,.0f} | {c123:>10,.0f} | {mean_c:>8,.0f} ± {std_c:<6,.0f}"
        )

    # 打印各段优化器更新步数确认（证明无 0 次更新）
    cls_steps = cnn_summary[f"分类 CNN (理论阈值 {THEORETICAL_THRESHOLD:.2f})"][42][1]["optimizer_steps_per_segment"]
    print(f"\n[零训练批次校验] 分类 CNN (种子 42) 5 个测试段优化器更新次数: {cls_steps}（全部 > 0）")

    # 打印事后天气对照量化结果
    strict_cls_auc, strict_cls_m = cnn_summary[f"分类 CNN (理论阈值 {THEORETICAL_THRESHOLD:.2f})"][42]
    print("\n【事后实测天气对照实验（种子 42，分类 CNN）】")
    print(
        f"  严格事前（当日仅日历）      : ROC-AUC = {strict_cls_auc:.4f} | "
        f"FP/FN = {strict_cls_m['fp']}/{strict_cls_m['fn']} | 假设错判损失 = {strict_cls_m['assumed_cost']:,.0f}"
    )
    print(
        f"  加入当日全天实测天气（事后）: ROC-AUC = {obs_auc:.4f} | "
        f"FP/FN = {obs_metrics['fp']}/{obs_metrics['fn']} | 假设错判损失 = {obs_metrics['assumed_cost']:,.0f}"
    )
    print(
        f"  事后天气信息带来的额外变化  : AUC +{obs_auc - strict_cls_auc:.4f}, "
        f"假设错判损失变化 {obs_metrics['assumed_cost'] - strict_cls_m['assumed_cost']:+,.0f}"
    )

    # 打印概率校准检验（检验 0.20 附近区间是否校准良好）
    evaluate_calibration(samples_strict["y_cls"][eval_mask], seed42_cls_probs[eval_mask], "分类 CNN 严格事前 (种子 42)")
    evaluate_calibration(samples_strict["y_cls"][eval_mask], lr_probs[eval_mask], "逻辑回归 严格事前")

    # 保存逐日预测明细 CSV，并按测试段输出分阶段成本拆解表
    daily_df = pd.DataFrame(all_daily_records)
    daily_df.to_csv(DAILY_LOG_PATH, index=False, encoding="utf-8-sig")
    print(f"\n[逐日预测日志] 已保存 {len(daily_df)} 条逐日明细至: {DAILY_LOG_PATH}")

    # 分测试段（Segment 1~5）核对各方案（严格事前、种子 42/确定性）错判损失稳定性
    strict_s42 = daily_df[
        (daily_df["feature_setting"] == "strict_calendar_only") & (daily_df["seed"].isin([-1, 42]))
    ]
    seg_pivot = strict_s42.pivot_table(
        index="model", columns="test_segment", values="assumed_cost", aggfunc="sum", fill_value=0.0
    )
    seg_pivot["合计"] = seg_pivot.sum(axis=1)
    print("\n【按 5 个连续测试段拆分的假设错判损失（严格事前，种子 42 / 确定性基线）】")
    print(seg_pivot.to_string(float_format=lambda x: f"{x:,.0f}"))

    # 绘制对比图并保存 PNG（横轴严格使用真实 1-based instant）
    try:
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))

        # 左图：多随机种子成本对比（展示各 CNN 的 3 种子波动范围 + 基线水平线）
        rule_name = f"过去{WINDOW_SIZE}天至少{RULE_MIN_HIGH_DAYS}天超{DEMAND_THRESHOLD}就雇"
        rule_cost = [m["assumed_cost"] for n, _, _, _, m in base_rows if n == rule_name][0]
        always_cost = [m["assumed_cost"] for n, _, _, _, m in base_rows if n == "每天都雇"][0]

        plot_labels = list(cnn_summary.keys())
        means = [np.mean([cnn_summary[lb][s][1]["assumed_cost"] for s in SEEDS]) for lb in plot_labels]
        stds = [np.std([cnn_summary[lb][s][1]["assumed_cost"] for s in SEEDS]) for lb in plot_labels]

        x_pos = np.arange(len(plot_labels))
        bars = axes[0].bar(
            x_pos, means, yerr=stds, capsize=6,
            color=["#2ecc71", "#3498db", "#e67e22"], edgecolor="black", alpha=0.88,
        )
        axes[0].axhline(rule_cost, color="#8e44ad", linestyle="--", linewidth=1.6, label=f"七日规则基线 ({rule_cost:,.0f})")
        axes[0].axhline(always_cost, color="#7f8c8d", linestyle=":", linewidth=1.6, label=f"每天都雇 ({always_cost:,.0f})")
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels(plot_labels, rotation=12)
        axes[0].set_title(
            f"严格事前滚动验证：{eval_day_count} 天假设错判损失 (3 种子均值±标准差)"
        )
        axes[0].set_ylabel(f"假设错判损失 (C_FP={C_FP:.0f}, C_FN={C_FN:.0f})")
        axes[0].legend()
        axes[0].grid(axis="y", alpha=0.3)
        for idx_b, b in enumerate(bars):
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                means[idx_b] + stds[idx_b] + 800,
                f"{means[idx_b]:,.0f}",
                ha="center", va="bottom", fontsize=9,
            )

        # 右图：真实需求量 vs. Pinball CNN (种子 42) 预测曲线，横轴严格使用真实 1-based instant
        eval_instants = samples_strict["instants"][eval_mask]
        axes[1].plot(eval_instants, samples_strict["y_reg"][eval_mask], label="真实租赁量 (count)", color="#1f77b4", alpha=0.75, linewidth=1.2)
        axes[1].plot(eval_instants, seed42_pinball_preds[eval_mask], label="Pinball CNN 预测 (严格事前, 种子42)", color="#e67e22", alpha=0.88, linewidth=1.2)
        axes[1].axhline(DEMAND_THRESHOLD, color="#d62728", linestyle="--", linewidth=1.3, label=f"经验阈值 ({DEMAND_THRESHOLD})")
        axes[1].set_title(
            f"滚动测试段真实租赁量 vs. Pinball CNN (instant {first_eval_instant}~{last_eval_instant})"
        )
        axes[1].set_xlabel("日期编号 (1-based instant)")
        axes[1].set_ylabel("每日租赁量 (count)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(PLOT_SAVE_PATH, dpi=150)
        print(f"[对比图表] 已保存至: {PLOT_SAVE_PATH}")
        # 若在交互式环境（如 Spyder）中运行，可正常弹窗显示；无界面批处理时不阻塞
        if os.environ.get("MPLBACKEND", "").lower() != "agg":
            try:
                plt.show()
            except Exception:
                pass
        plt.close(fig)
    except ImportError:
        print("\n提示：未安装 matplotlib，跳过画图。")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
