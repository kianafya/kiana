"""
Pedal Bikeshare 需求预测与拖车调度决策 —— 注意力机制改进版双分支 1D-CNN（注意力集中改进）

核心改进说明（在 `代码1.py` 严格时间滚动验证与全部边界防护基础上升级）：
1. 【ECA 超轻量通道注意力模块 (ECA1D)】：
   - 针对 366 天小样本专门设计，用仅含 3 个参数的跨通道 1D 卷积 + 残差门控 (0.5 + Sigmoid)
     自适应放大关键趋势通道、抑制噪声通道，避免传统重型全连接注意力在小训练集上过拟合。
2. 【当日条件引导的凸组合时间注意力池化 (CalendarGuidedTemporalAttentionPool)】：
   - 保持与普通双分支 CNN 完全同构的卷积主干、当日分支与融合头（严格单一变量控制）；
   - 将粗糙的等权平均池化 AdaptiveAvgPool1d(1) 升级为以“预测当日特征编码”为引导的加性时间注意力池化，
     引入相对时间步偏置（区分 t-7 上周同期 ... t-1 昨日）并对打分向量零初始化，使第 0 步平滑等价于均匀池化，
     训练中自动将权重聚焦到关键历史日。
3. 【严格同条件 A/B 消融对照 + 注意力可解释性输出】：
   - 在完全相同的滚动切分（前 112 天初始历史，后 254 天分 5 段）、相同严格事前特征、相同超参数与 3 个随机种子 (42/7/123) 下，
     同台对比：3 个传统基线 vs. 普通双分支 1D-CNN（无注意力）vs. 注意力双分支 1D-CNN；
   - 新增第 7 项自动化自检：验证时间注意力权重形状、非负性与概率归一化（逐样本权重和 = 1.0）；
   - 导出过去 7 天 (t-7 ~ t-1) 在工作日与休息日下的注意力权重分布，并生成三联消融与可解释性对比图。
"""

import os                                        # 文件路径与目录操作
import random                                    # Python 内置随机数模块
import warnings                                  # 过滤非关键警告
import numpy as np                               # 数值计算与矩阵操作
import pandas as pd                              # 表格数据读取与处理
import torch                                     # PyTorch 深度学习框架
import torch.nn as nn                            # 神经网络层与损失函数模块
from torch.utils.data import Dataset, DataLoader  # 数据集封装与分批加载器
from sklearn.preprocessing import StandardScaler  # 标准化工具（均值 0、方差 1）
from sklearn.linear_model import LogisticRegression  # 逻辑回归基线
from sklearn.metrics import (                    # 评估指标函数
    accuracy_score,                              # 分类准确率
    brier_score_loss,                            # Brier 概率校准误差（越低越好）
    confusion_matrix,                            # 混淆矩阵（固定 labels=[0, 1]）
    mean_absolute_error,                         # 平均绝对误差 MAE
    mean_squared_error,                          # 均方误差 MSE
    roc_auc_score,                               # ROC-AUC 排序区分指标
)

# ==========================================
# 1. 全局配置与超参数（与 代码1.py 保持完全一致，确保公平 A/B 对比）
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # 当前脚本所在目录
DATA_PATH = (
    os.path.join(SCRIPT_DIR, "pedal_bikeshare_data.csv")
    if os.path.exists(os.path.join(SCRIPT_DIR, "pedal_bikeshare_data.csv"))
    else r"E:\自行车\pedal_bikeshare_data.csv"
)                                                # 自动定位数据集路径
DAILY_LOG_PATH = os.path.join(SCRIPT_DIR, "注意力集中改进_逐日预测与注意力明细.csv")  # 逐日明细 CSV
PLOT_SAVE_PATH = os.path.join(SCRIPT_DIR, "注意力集中改进_消融与权重对比图.png")      # 结果图表 PNG

WINDOW_SIZE = 7                                  # 历史滑动窗口长度：用过去 7 天 (t-7 ~ t-1) 预测第 t 天
INITIAL_HISTORY_DAYS = 112                       # 初始历史天数（instant 1~112）
N_ROLLING_SEGMENTS = 5                           # 余下 254 天切为 5 个连续测试段
DEMAND_THRESHOLD = 6000                          # 高需求经验阈值（count > 6000）
RULE_MIN_HIGH_DAYS = 2                           # 七日规则基线参数

# 假设错判成本（所有金额均为评估日内按此假设单价计算的错判损失）
C_FP = 500.0                                     # 假设单次误雇成本（False Positive）
C_FN = 2000.0                                    # 假设单次漏雇成本（False Negative）
THEORETICAL_THRESHOLD = C_FP / (C_FP + C_FN)     # 理论成本阈值 t* = 0.20（假设概率校准良好）

# 训练超参数（普通 CNN 与 注意力 CNN 完全一致）
SEEDS = [42, 7, 123]                             # 多随机种子检验稳定性
BATCH_SIZE = 32                                  # 训练批大小
EPOCHS = 120                                     # 每段固定训练轮数
LR = 1.5e-3                                      # AdamW 初始学习率
WEIGHT_DECAY = 1e-2                              # AdamW 解耦权重衰减系数

REQUIRED_COLUMNS = [                             # 必填列清单
    "instant", "season", "mnth", "holiday", "weekday",
    "workingday", "weathersit", "temp", "hum", "windspeed", "count",
]
VALID_MODES = ("classification", "regression_mse", "regression_pinball")  # 合法任务模式
VALID_ARCHS = ("plain_cnn", "attention_cnn")     # 合法网络架构（普通双分支 CNN vs 注意力双分支 CNN）


def set_seed(seed: int):
    """固定所有随机源，保证同平台可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. 严格数据校验与特征工程（继承全部 P2/P3 防护）
# ==========================================
def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """校验必填列、无缺失/无穷值、instant 唯一且严格连续（差值为 1）、count 非负"""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"数据缺少必需列: {missing_cols}")

    work_df = df.copy()
    for col in REQUIRED_COLUMNS:
        numeric_col = pd.to_numeric(work_df[col], errors="coerce")
        bad_mask = numeric_col.isna() | (~np.isfinite(numeric_col))
        if bad_mask.any():
            bad_rows = work_df.index[bad_mask].tolist()[:10]
            raise ValueError(
                f"列 '{col}' 存在 {int(bad_mask.sum())} 个缺失或无效数值（示例行索引: {bad_rows}）。"
            )
        work_df[col] = numeric_col

    if not np.all(np.isclose(work_df["instant"], np.round(work_df["instant"]))):
        raise ValueError("列 'instant' 包含非整数值。")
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
        raise ValueError(f"列 'instant' 存在日期断档（非连续历史），示例位置: {gap_desc}。")

    if (work_df["count"] < 0).any():
        raise ValueError("列 'count' 存在负数。")
    if not work_df["weathersit"].isin([1, 2, 3, 4]).all():
        bad_w = sorted(work_df.loc[~work_df["weathersit"].isin([1, 2, 3, 4]), "weathersit"].unique().tolist())
        raise ValueError(f"列 'weathersit' 包含非法编码: {bad_w}。")

    return work_df


def engineer_features(df: pd.DataFrame):
    """构造周期特征、天气 One-Hot 与温度二次项，分离严格事前日历特征与事后实测天气特征"""
    work_df = validate_dataframe(df)

    # 月份与星期的周期正弦/余弦编码
    work_df["mnth_sin"] = np.sin(2 * np.pi * work_df["mnth"] / 12.0)
    work_df["mnth_cos"] = np.cos(2 * np.pi * work_df["mnth"] / 12.0)
    work_df["weekday_sin"] = np.sin(2 * np.pi * work_df["weekday"] / 7.0)
    work_df["weekday_cos"] = np.cos(2 * np.pi * work_df["weekday"] / 7.0)

    # 天气独热编码
    work_df["weather_1"] = (work_df["weathersit"] == 1).astype(np.float32)
    work_df["weather_2"] = (work_df["weathersit"] == 2).astype(np.float32)
    work_df["weather_3"] = (work_df["weathersit"] == 3).astype(np.float32)
    work_df["weather_4"] = (work_df["weathersit"] == 4).astype(np.float32)

    # 温度二次项
    work_df["temp_sq"] = work_df["temp"] ** 2

    # 当日严格事前可用特征（仅日历）
    calendar_today_cols = [
        "holiday", "workingday",
        "mnth_sin", "mnth_cos",
        "weekday_sin", "weekday_cos",
    ]
    # 当日事后实测天气特征（仅用于对照实验）
    weather_cols = [
        "temp", "temp_sq", "hum", "windspeed",
        "weather_1", "weather_2", "weather_3", "weather_4",
    ]
    # 历史窗口特征（t-7 ~ t-1 的日历、天气和已发生的真实 count）
    seq_cols = calendar_today_cols + weather_cols + ["count"]

    return work_df, calendar_today_cols, calendar_today_cols + weather_cols, seq_cols


def build_samples(
    df: pd.DataFrame,
    today_cols: list,
    seq_cols: list,
    window_size: int,
    demand_threshold: float,
):
    """按滑动窗口构造零泄露样本，保存真实 1-based instant 与当日是否工作日标志"""
    if window_size < 1:
        raise ValueError(f"WINDOW_SIZE 必须 >= 1，当前为 {window_size}。")
    if len(df) <= window_size:
        raise ValueError(
            f"数据总行数 ({len(df)}) 不足以构造长度为 {window_size} 的历史窗口（至少需 {window_size + 1} 行）。"
        )

    seq_mat = df[seq_cols].values.astype(np.float32)
    today_mat = df[today_cols].values.astype(np.float32)
    counts = df["count"].values.astype(np.float32)
    instant_vals = df["instant"].values.astype(np.int64)
    workingday_vals = df["workingday"].values.astype(np.int64)

    X_seq, X_today, y_reg, y_cls, instants, workingdays, prev_high_counts = [], [], [], [], [], [], []
    for t in range(window_size, len(df)):
        hist_counts = counts[t - window_size : t]
        X_seq.append(seq_mat[t - window_size : t])
        X_today.append(today_mat[t])
        y_reg.append(counts[t])
        y_cls.append(1.0 if counts[t] > demand_threshold else 0.0)
        instants.append(instant_vals[t])
        workingdays.append(workingday_vals[t])
        prev_high_counts.append(int(np.sum(hist_counts > demand_threshold)))

    return {
        "X_seq": np.array(X_seq, dtype=np.float32),
        "X_today": np.array(X_today, dtype=np.float32),
        "y_reg": np.array(y_reg, dtype=np.float32),
        "y_cls": np.array(y_cls, dtype=np.float32),
        "instants": np.array(instants, dtype=np.int64),
        "workingdays": np.array(workingdays, dtype=np.int64),
        "prev_high_counts": np.array(prev_high_counts, dtype=np.int64),
    }


def make_rolling_segments(instants: np.ndarray, initial_history_days: int, n_segments: int):
    """构建严格按时间顺序扩展的 5 段滚动测试切分"""
    if n_segments < 1:
        raise ValueError(f"N_ROLLING_SEGMENTS 必须 >= 1，当前为 {n_segments}。")

    eval_indices = np.where(instants > initial_history_days)[0]
    if len(eval_indices) < n_segments:
        raise ValueError(
            f"初始历史 {initial_history_days} 天后仅剩 {len(eval_indices)} 个样本，不足以切分 {n_segments} 段。"
        )

    segment_splits = np.array_split(eval_indices, n_segments)
    folds = []
    for seg_id, val_idx in enumerate(segment_splits, start=1):
        first_val_instant = int(instants[val_idx[0]])
        train_idx = np.where(instants < first_val_instant)[0]
        if len(train_idx) < 2:
            raise ValueError(f"第 {seg_id} 测试段训练样本仅 {len(train_idx)} 条（至少需要 2 条）。")
        if len(val_idx) == 0:
            raise ValueError(f"第 {seg_id} 测试段验证样本为空。")
        folds.append((seg_id, train_idx, val_idx))

    return folds


class BikeshareDualDataset(Dataset):
    """PyTorch 双分支数据集封装"""
    def __init__(self, X_seq, X_today, y):
        # 将 (N, L, C) 转置为 Conv1d 所需的 (N, C, L)
        self.X_seq = torch.tensor(np.transpose(X_seq, (0, 2, 1)), dtype=torch.float32)
        self.X_today = torch.tensor(X_today, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_seq[idx], self.X_today[idx], self.y[idx]


# ==========================================
# 3. 模型定义：普通双分支 1D-CNN vs. 注意力改进双分支 1D-CNN
# ==========================================
class DualBranchBikeshareCNN(nn.Module):
    """基线网络：普通双分支 1D-CNN（使用等权重全局平均池化，无注意力机制）"""
    def __init__(self, seq_channels: int, today_dim: int):
        super().__init__()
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
        self.today_branch = nn.Sequential(
            nn.Linear(today_dim, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(32 + 24, 24),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq, x_today, return_attn: bool = False):
        h_seq = self.cnn_branch(x_seq)
        h_today = self.today_branch(x_today)
        out = self.head(torch.cat([h_seq, h_today], dim=1)).squeeze(-1)
        if return_attn:
            # 普通平均池化等价于对过去 L 天赋予均匀权重 1/L
            L = x_seq.shape[-1]
            uniform_w = torch.full((x_seq.shape[0], L), 1.0 / L, device=x_seq.device)
            return out, uniform_w
        return out


class ECA1D(nn.Module):
    """
    【改进模块 1：ECA 超轻量一维通道注意力 (Efficient Channel Attention)】
    原理：
      - 针对 366 天小样本，传统 SE 全连接层参数较多易过拟合；
      - ECA 先沿时间轴做全局平均池化得到各通道摘要 (B, 1, C)，再用核宽为 3 的跨通道 1D 卷积（仅 3 个参数！）
        捕捉相邻特征通道交互，配合以 1.0 为中心的门控 (0.5 + Sigmoid) 动态增强关键趋势通道、抑制噪声通道。
    """
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)                  # (B, C, L) -> (B, C, 1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x).transpose(1, 2)                     # (B, 1, C)
        gate = torch.sigmoid(self.conv(y)).transpose(1, 2)       # (B, C, 1)，0~1 通道重要性权重
        return x * (0.5 + gate)


class CalendarGuidedTemporalAttentionPool(nn.Module):
    """
    【改进模块 2：当日条件引导的凸组合时间注意力池化 (Conditioned Convex Attention Pooling)】
    原理：
      - 直接替代普通 CNN 中的等权重全局平均池化 AdaptiveAvgPool1d(1)，严格控制参数量防过拟合；
      - 结合历史各时间步特征 h_t、预测当日特征编码 h_today（截断反向梯度避免干扰当日主干）
        以及相对时间位置编码 pos_emb (区分 t-7 .. t-1)，通过 Bahdanau 加性注意力计算过去 L 天权重 alpha；
      - 对打分向量零初始化，使第 0 步精确退化为等权重平均池化 (1/L)，训练中平滑聚焦关键历史日。
    """
    def __init__(self, seq_channels: int, today_dim: int, window_size: int, attn_dim: int = 16):
        super().__init__()
        self.w_seq = nn.Linear(seq_channels, attn_dim, bias=False)    # 映射历史每一步特征 -> (B, L, attn_dim)
        self.w_today = nn.Linear(today_dim, attn_dim, bias=True)      # 映射当日条件特征 -> (B, 1, attn_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, window_size, attn_dim))  # 相对时间步位置编码 (t-7 .. t-1)
        self.v_score = nn.Linear(attn_dim, 1, bias=False)             # 打分向量 -> (B, L, 1)
        nn.init.zeros_(self.v_score.weight)

    def forward(self, seq_feats: torch.Tensor, today_feat: torch.Tensor):
        # seq_feats: (B, C, L) -> x: (B, L, C)
        x = seq_feats.transpose(1, 2)
        h_s = self.w_seq(x)                                           # (B, L, attn_dim)
        h_q = self.w_today(today_feat.detach()).unsqueeze(1)          # (B, 1, attn_dim)，只读条件不干扰当日分支梯度

        if x.shape[1] == self.pos_emb.shape[1]:
            pos = self.pos_emb
        else:
            pos = nn.functional.interpolate(
                self.pos_emb.transpose(1, 2), size=x.shape[1], mode="linear", align_corners=False
            ).transpose(1, 2)

        energy = torch.tanh(h_s + h_q + pos)                          # 加性融合激活 (B, L, attn_dim)
        scores = self.v_score(energy).squeeze(-1)                     # (B, L)
        attn_weights = torch.softmax(scores, dim=-1)                  # (B, L)，非负且逐样本和严格为 1
        context = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # 凸组合加权池化 -> (B, C)
        return context, attn_weights


class AttentionDualBranchCNN(nn.Module):
    """
    注意力集中改进版双分支 1D-CNN（严格同构消融设计）：
      - 卷积主干 (14->24->32)、当日分支 (today_dim->24)、融合头 (56->24->1) 及 Dropout/BatchNorm
        与普通 DualBranchBikeshareCNN 保持 100% 一致；
      - 唯一结构升级：将等权重 AdaptiveAvgPool1d(1) 升级为【ECA1D 通道注意力 + 当日条件时间注意力池化】，
        严格单一变量消融，防止小样本过拟合的同时聚焦关键气象/趋势通道与关键历史日。
    """
    def __init__(self, seq_channels: int, today_dim: int, window_size: int = WINDOW_SIZE):
        super().__init__()
        self.conv_backbone = nn.Sequential(
            nn.Conv1d(in_channels=seq_channels, out_channels=24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(in_channels=24, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        # 改进 1：ECA 超轻量通道注意力
        self.channel_attn = ECA1D(kernel_size=3)

        # 当日分支（与普通双分支 CNN 完全同构）
        self.today_branch = nn.Sequential(
            nn.Linear(today_dim, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # 改进 2：当日条件引导的时间注意力池化（替代等权 AdaptiveAvgPool1d）
        self.temporal_attn_pool = CalendarGuidedTemporalAttentionPool(
            seq_channels=32, today_dim=24, window_size=window_size, attn_dim=16
        )

        # 融合预测头（与普通双分支 CNN 完全同构：56 -> 24 -> 1）
        self.head = nn.Sequential(
            nn.Linear(32 + 24, 24),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_today: torch.Tensor, return_attn: bool = False):
        h_map = self.conv_backbone(x_seq)                             # (B, 32, L)
        h_map = self.channel_attn(h_map)                              # 通道注意力重标定 -> (B, 32, L)
        h_today = self.today_branch(x_today)                          # 当日特征编码 -> (B, 24)
        h_seq, attn_weights = self.temporal_attn_pool(h_map, h_today) # 时间注意力池化 -> (B, 32), (B, L)
        out = self.head(torch.cat([h_seq, h_today], dim=1)).squeeze(-1)
        if return_attn:
            return out, attn_weights
        return out


class PinballLoss(nn.Module):
    """非对称分位数损失（Pinball Loss）"""
    def __init__(self, quantile: float):
        super().__init__()
        if not (0.0 < quantile < 1.0):
            raise ValueError(f"分位数 quantile 必须在 (0, 1) 之间，当前为 {quantile}。")
        self.q = quantile

    def forward(self, y_pred, y_true):
        err = y_true - y_pred
        return torch.mean(torch.maximum(self.q * err, (self.q - 1.0) * err))


# ==========================================
# 4. 标准化、批次校验、安全指标与校准分析
# ==========================================
def standardize_fold(X_seq_tr, X_today_tr, X_seq_va, X_today_va):
    """仅用当前训练段统计量做标准化"""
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
    """强制校验训练样本 >= 2 且 DataLoader 批次数 > 0"""
    n_samples = len(y_tr)
    if n_samples < 2:
        raise ValueError(f"训练样本不足（仅 {n_samples} 条），至少需要 2 条样本以支持 BatchNorm。")

    eff_bs = min(batch_size, n_samples)
    drop_last = (n_samples % eff_bs == 1)
    loader = DataLoader(
        BikeshareDualDataset(X_seq_tr, X_today_tr, y_tr),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=drop_last,
    )
    if len(loader) == 0:
        raise ValueError(f"训练 DataLoader 批次数为 0（样本数={n_samples}, batch_size={batch_size}）。")
    return loader


def safe_roc_auc(y_true_bin, y_scores):
    """单类安全 ROC-AUC：若仅单一类别则返回 None"""
    if len(np.unique(y_true_bin)) < 2:
        return None
    return float(roc_auc_score(y_true_bin, y_scores))


def compute_decision_metrics(y_true_bin, y_pred_bin, c_fp: float = C_FP, c_fn: float = C_FN):
    """固定 labels=[0, 1] 计算混淆矩阵与假设错判损失"""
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
    """输出 Brier Score 与概率区间分箱校准对比表"""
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
            print(
                f"  [{lo:.2f}, {hi_label:.2f})  | {cnt:>4} | {probs[mask].mean():>11.1%} | "
                f"{y_true_bin[mask].mean():>13.1%} | {int(y_true_bin[mask].sum()):>12}"
            )
    return brier


def classify_error_label(y_true: int, y_pred: int) -> str:
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 1:
        return "FP"
    if y_true == 1 and y_pred == 0:
        return "FN"
    return "TN"


def make_daily_records(
    samples: dict,
    eval_mask: np.ndarray,
    seg_map: np.ndarray,
    scores: np.ndarray,
    decisions: np.ndarray,
    attn_matrix: np.ndarray,
    model_name: str,
    feature_setting: str,
    seed: int,
):
    """生成逐日预测、错判损失及过去 L 天时间注意力权重明细"""
    records = []
    L = samples["X_seq"].shape[1]
    for idx in np.where(eval_mask)[0]:
        yt = int(samples["y_cls"][idx])
        yp = int(decisions[idx])
        err_type = classify_error_label(yt, yp)
        day_cost = C_FP if err_type == "FP" else (C_FN if err_type == "FN" else 0.0)
        row = {
            "instant": int(samples["instants"][idx]),
            "test_segment": int(seg_map[idx]),
            "workingday": int(samples["workingdays"][idx]),
            "feature_setting": feature_setting,
            "model": model_name,
            "seed": seed,
            "true_count": float(samples["y_reg"][idx]),
            "true_high": yt,
            "pred_score": float(scores[idx]),
            "hire_decision": yp,
            "error_type": err_type,
            "assumed_cost": float(day_cost),
        }
        # 记录 t-L .. t-1 每一天的时间注意力权重（基线模型填 NaN）
        for step_i in range(L):
            lag_day = L - step_i  # lag_7 .. lag_1
            row[f"attn_t_minus_{lag_day}"] = (
                float(attn_matrix[idx, step_i]) if attn_matrix is not None else np.nan
            )
        records.append(row)
    return records


# ==========================================
# 5. 基线模型与通用滚动 CNN 执行器（支持 plain_cnn 与 attention_cnn）
# ==========================================
def run_rolling_baselines(samples: dict, folds: list, feature_setting: str):
    """运行每天都雇、七日规则、逻辑回归三大基线"""
    n_total = len(samples["y_cls"])
    eval_mask = np.zeros(n_total, dtype=bool)
    seg_map = np.zeros(n_total, dtype=np.int64)
    for seg_id, _, val_idx in folds:
        eval_mask[val_idx] = True
        seg_map[val_idx] = seg_id

    all_records = []
    summary_rows = []

    # 基线 1：每天都雇
    scores_always = np.ones(n_total, dtype=np.float32)
    dec_always = np.ones(n_total, dtype=np.int64)
    m_always = compute_decision_metrics(samples["y_cls"][eval_mask], dec_always[eval_mask])
    summary_rows.append(("每天都雇", feature_setting, -1, None, m_always))
    all_records.extend(
        make_daily_records(samples, eval_mask, seg_map, scores_always, dec_always, None, "每天都雇", feature_setting, -1)
    )

    # 基线 2：七日规则
    rule_name = f"过去{WINDOW_SIZE}天至少{RULE_MIN_HIGH_DAYS}天超{DEMAND_THRESHOLD}就雇"
    scores_rule = samples["prev_high_counts"].astype(np.float32)
    dec_rule = (samples["prev_high_counts"] >= RULE_MIN_HIGH_DAYS).astype(np.int64)
    m_rule = compute_decision_metrics(samples["y_cls"][eval_mask], dec_rule[eval_mask])
    summary_rows.append((
        rule_name, feature_setting, -1,
        safe_roc_auc(samples["y_cls"][eval_mask], scores_rule[eval_mask]), m_rule,
    ))
    all_records.extend(
        make_daily_records(samples, eval_mask, seg_map, scores_rule, dec_rule, None, rule_name, feature_setting, -1)
    )

    # 基线 3：逻辑回归
    lr_probs = np.zeros(n_total, dtype=np.float32)
    for seg_id, train_idx, val_idx in folds:
        y_tr = samples["y_cls"][train_idx].astype(int)
        if len(np.unique(y_tr)) < 2:
            raise ValueError(f"逻辑回归在第 {seg_id} 测试段训练集仅含单一类别。")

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
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf.fit(scaler.fit_transform(X_tr_flat), y_tr)
        lr_probs[val_idx] = clf.predict_proba(scaler.transform(X_va_flat))[:, 1]

    lr_dec = (lr_probs > THEORETICAL_THRESHOLD).astype(np.int64)
    lr_auc = safe_roc_auc(samples["y_cls"][eval_mask], lr_probs[eval_mask])
    lr_name = f"逻辑回归 (阈值 {THEORETICAL_THRESHOLD:.2f})"
    m_lr = compute_decision_metrics(samples["y_cls"][eval_mask], lr_dec[eval_mask])
    summary_rows.append((lr_name, feature_setting, -1, lr_auc, m_lr))
    all_records.extend(
        make_daily_records(samples, eval_mask, seg_map, lr_probs, lr_dec, None, lr_name, feature_setting, -1)
    )

    return summary_rows, all_records, eval_mask, seg_map, lr_probs


def run_rolling_cnn(
    samples: dict,
    folds: list,
    arch: str,
    mode: str,
    seed: int,
    feature_setting: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
):
    """在相同滚动切分上训练并评估普通 CNN (plain_cnn) 或注意力改进 CNN (attention_cnn)"""
    if arch not in VALID_ARCHS:
        raise ValueError(f"不支持的 arch='{arch}'，合法取值为: {VALID_ARCHS}")
    if mode not in VALID_MODES:
        raise ValueError(f"不支持的 mode='{mode}'，合法取值为: {VALID_MODES}")

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_total = len(samples["y_cls"])
    L = samples["X_seq"].shape[1]
    seq_channels = samples["X_seq"].shape[2]
    today_dim = samples["X_today"].shape[1]

    eval_mask = np.zeros(n_total, dtype=bool)
    seg_map = np.zeros(n_total, dtype=np.int64)
    oof_scores = np.zeros(n_total, dtype=np.float32)
    oof_attn = np.zeros((n_total, L), dtype=np.float32)
    step_counts = []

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
                raise ValueError(f"{arch} 分类模式在第 {seg_id} 段训练集仅含单一类别。")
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

        train_loader = build_checked_train_loader(X_seq_tr, X_today_tr, y_tr, batch_size=batch_size)
        val_loader = DataLoader(
            BikeshareDualDataset(X_seq_va, X_today_va, y_va),
            batch_size=batch_size,
            shuffle=False,
        )

        if arch == "plain_cnn":
            model = DualBranchBikeshareCNN(seq_channels=seq_channels, today_dim=today_dim).to(device)
        else:
            model = AttentionDualBranchCNN(
                seq_channels=seq_channels, today_dim=today_dim, window_size=L
            ).to(device)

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

        if optimizer_steps == 0:
            raise RuntimeError(f"{arch} 在第 {seg_id} 测试段优化器更新次数为 0！")
        step_counts.append(optimizer_steps)

        model.eval()
        val_outs, val_attns = [], []
        with torch.no_grad():
            for bx_seq, bx_today, _ in val_loader:
                bx_seq, bx_today = bx_seq.to(device), bx_today.to(device)
                out, attn_w = model(bx_seq, bx_today, return_attn=True)
                val_outs.append(out.cpu().numpy())
                val_attns.append(attn_w.cpu().numpy())

        raw_out = np.concatenate(val_outs)
        oof_attn[val_idx] = np.vstack(val_attns)

        if mode == "classification":
            oof_scores[val_idx] = 1.0 / (1.0 + np.exp(-raw_out))
        else:
            oof_scores[val_idx] = raw_out * y_scale

    prefix = "普通CNN" if arch == "plain_cnn" else "注意力CNN"
    if mode == "classification":
        decisions = (oof_scores > THEORETICAL_THRESHOLD).astype(np.int64)
        model_label = f"{prefix}-分类 (理论阈值 {THEORETICAL_THRESHOLD:.2f})"
    elif mode == "regression_mse":
        decisions = (oof_scores > DEMAND_THRESHOLD).astype(np.int64)
        model_label = f"{prefix}-MSE (阈值 {DEMAND_THRESHOLD})"
    else:
        decisions = (oof_scores > DEMAND_THRESHOLD).astype(np.int64)
        model_label = f"{prefix}-Pinball (阈值 {DEMAND_THRESHOLD})"

    auc_val = safe_roc_auc(samples["y_cls"][eval_mask], oof_scores[eval_mask])
    metrics = compute_decision_metrics(samples["y_cls"][eval_mask], decisions[eval_mask])
    if mode == "classification":
        metrics["brier"] = float(brier_score_loss(samples["y_cls"][eval_mask], oof_scores[eval_mask]))
    else:
        metrics["rmse"] = float(np.sqrt(mean_squared_error(samples["y_reg"][eval_mask], oof_scores[eval_mask])))
        metrics["mae"] = float(mean_absolute_error(samples["y_reg"][eval_mask], oof_scores[eval_mask]))
    metrics["optimizer_steps_per_segment"] = step_counts

    records = make_daily_records(
        samples, eval_mask, seg_map, oof_scores, decisions, oof_attn, model_label, feature_setting, seed
    )
    return model_label, auc_val, metrics, oof_scores, oof_attn, records


# ==========================================
# 6. 自动化边界与注意力性质自检（共 7 项）
# ==========================================
def run_unit_checks(raw_df: pd.DataFrame):
    """运行 7 项自动化自检（原 6 项数据/训练防护 + 新增注意力归一化性质检验）"""
    print("=" * 94)
    print("【自动化边界与注意力机制自检】开始验证 7 项核心性质...")

    # 1) 缺失 count 拦截
    df_nan = raw_df.copy()
    df_nan.loc[df_nan.index[-1], "count"] = np.nan
    try:
        validate_dataframe(df_nan)
        raise AssertionError("缺失 count 未被拦截")
    except ValueError:
        print("  [PASS 1/7] 缺失需求 (NaN count) 已被明确拦截。")

    # 2) 日期断档拦截
    df_gap = raw_df[raw_df["instant"] != 4].copy()
    try:
        validate_dataframe(df_gap)
        raise AssertionError("日期断档未被拦截")
    except ValueError:
        print("  [PASS 2/7] 日期断档 (删除 instant=4) 已被明确拦截。")

    # 3) 短数据空窗口拦截
    df_short, cal_cols, _, seq_cols = engineer_features(raw_df.head(7))
    try:
        build_samples(df_short, cal_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
        raise AssertionError("短数据空窗口未被拦截")
    except ValueError:
        print("  [PASS 3/7] 短数据空窗口 (仅 7 行) 已被明确拦截。")

    # 4) 单类标签安全处理
    df_full, cal_cols, _, seq_cols = engineer_features(raw_df)
    s_single = build_samples(df_full, cal_cols, seq_cols, WINDOW_SIZE, demand_threshold=10000)
    m_single = compute_decision_metrics(s_single["y_cls"], np.zeros_like(s_single["y_cls"]))
    assert m_single["tn"] == len(s_single["y_cls"]) and safe_roc_auc(s_single["y_cls"], np.zeros_like(s_single["y_cls"])) is None
    print("  [PASS 4/7] 单类标签混淆矩阵解包正常且 ROC-AUC 安全返回 None。")

    # 5) 零训练批次拦截
    try:
        build_checked_train_loader(
            np.zeros((1, WINDOW_SIZE, len(seq_cols)), dtype=np.float32),
            np.zeros((1, len(cal_cols)), dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            batch_size=32,
        )
        raise AssertionError("单样本零批次未被拦截")
    except ValueError:
        print("  [PASS 5/7] 零训练批次保护生效，杜绝 0 次更新模型进入评分。")

    # 6) 非法 mode / arch 拦截
    s_ok = build_samples(df_full, cal_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
    f_ok = make_rolling_segments(s_ok["instants"], INITIAL_HISTORY_DAYS, N_ROLLING_SEGMENTS)
    try:
        run_rolling_cnn(s_ok, f_ok, arch="attention_cnn", mode="typo_mode", seed=42, feature_setting="strict", epochs=1)
        raise AssertionError("非法 mode 未被拦截")
    except ValueError:
        print("  [PASS 6/7] 非法 mode / arch 参数已被明确拦截。")

    # 7) 注意力模块前向维度、非负性与归一化（和为 1.0）校验
    attn_net = AttentionDualBranchCNN(seq_channels=len(seq_cols), today_dim=len(cal_cols), window_size=WINDOW_SIZE)
    attn_net.eval()
    with torch.no_grad():
        dummy_x_seq = torch.randn(8, len(seq_cols), WINDOW_SIZE)
        dummy_x_today = torch.randn(8, len(cal_cols))
        pred_out, attn_w = attn_net(dummy_x_seq, dummy_x_today, return_attn=True)
    assert pred_out.shape == (8,) and attn_w.shape == (8, WINDOW_SIZE)
    assert torch.all(attn_w >= 0.0) and torch.allclose(attn_w.sum(dim=-1), torch.ones(8), atol=1e-5)
    print("  [PASS 7/7] 注意力模块输出维度正确，时间注意力权重全部非负且逐样本和严格等于 1.0。")
    print("所有 7 项自动化自检全部通过！\n")


# ==========================================
# 7. 主实验：普通 1D-CNN vs. 注意力改进 1D-CNN 全面消融对比
# ==========================================
def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"未找到数据文件：{DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH)
    run_unit_checks(raw_df)

    df, cal_today_cols, full_today_cols, seq_cols = engineer_features(raw_df)
    samples_strict = build_samples(df, cal_today_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
    folds_strict = make_rolling_segments(samples_strict["instants"], INITIAL_HISTORY_DAYS, N_ROLLING_SEGMENTS)

    eval_day_count = sum(len(v) for _, _, v in folds_strict)
    first_eval_instant = int(samples_strict["instants"][folds_strict[0][2][0]])
    last_eval_instant = int(samples_strict["instants"][folds_strict[-1][2][-1]])

    print("=" * 94)
    print(
        f"【严格事前时间滚动 A/B 消融实验】总天数: {len(df)} | 初始历史: instant 1~{INITIAL_HISTORY_DAYS} | "
        f"测试段: {N_ROLLING_SEGMENTS} 段 (instant {first_eval_instant}~{last_eval_instant}，共 {eval_day_count} 评估日)"
    )
    print(
        f"经验高需求阈值: count > {DEMAND_THRESHOLD} | 假设错判成本: C_FP={C_FP:.0f}, C_FN={C_FN:.0f} | "
        f"理论成本阈值 t*={THEORETICAL_THRESHOLD:.2f}"
    )
    print("=" * 94)

    all_daily_records = []

    # 1) 运行 3 个传统基线
    base_rows, base_records, eval_mask, seg_map, lr_probs = run_rolling_baselines(
        samples_strict, folds_strict, feature_setting="strict_calendar_only"
    )
    all_daily_records.extend(base_records)

    # 2) 同条件运行 普通双分支 1D-CNN vs. 注意力双分支 1D-CNN（3 种模式 × 3 个随机种子）
    ablation_results = {}  # (arch, mode) -> { "label": str, "seeds": {seed: (auc, metrics)} }
    attn_cls_s42_probs = None
    attn_pinball_s42_preds = None
    attn_pinball_weights_list = []

    for mode in VALID_MODES:
        for arch in VALID_ARCHS:
            for seed in SEEDS:
                label, auc_val, metrics, scores, attn_mat, recs = run_rolling_cnn(
                    samples_strict, folds_strict, arch=arch, mode=mode, seed=seed,
                    feature_setting="strict_calendar_only",
                )
                entry = ablation_results.setdefault((arch, mode), {"label": label, "seeds": {}})
                entry["seeds"][seed] = (auc_val, metrics)
                all_daily_records.extend(recs)

                if arch == "attention_cnn" and mode == "classification" and seed == 42:
                    attn_cls_s42_probs = scores.copy()
                if arch == "attention_cnn" and mode == "regression_pinball":
                    attn_pinball_weights_list.append(attn_mat[eval_mask])
                    if seed == 42:
                        attn_pinball_s42_preds = scores.copy()

    # 3) 事后实测天气对照（种子 42：普通分类 CNN vs 注意力分类 CNN）
    samples_obs = build_samples(df, full_today_cols, seq_cols, WINDOW_SIZE, DEMAND_THRESHOLD)
    folds_obs = make_rolling_segments(samples_obs["instants"], INITIAL_HISTORY_DAYS, N_ROLLING_SEGMENTS)
    _, plain_obs_auc, plain_obs_m, _, _, plain_obs_recs = run_rolling_cnn(
        samples_obs, folds_obs, arch="plain_cnn", mode="classification", seed=42,
        feature_setting="with_observed_weather",
    )
    _, attn_obs_auc, attn_obs_m, _, _, attn_obs_recs = run_rolling_cnn(
        samples_obs, folds_obs, arch="attention_cnn", mode="classification", seed=42,
        feature_setting="with_observed_weather",
    )
    all_daily_records.extend(plain_obs_recs)
    all_daily_records.extend(attn_obs_recs)

    # 4) 输出一：预测准确性核心指标 A/B 对比表（3 种子均值 ± 标准差）
    print("\n【一、注意力机制对预测准确性的提升（严格事前，3 个随机种子 42/7/123 均值 ± 标准差）】")
    acc_header = (
        f"{'任务与模型':<34} | {'分类准确率 Acc':>16} | {'ROC-AUC / RMSE':>18} | {'Brier / MAE':>16}"
    )
    print(acc_header)
    print("-" * len(acc_header))
    for mode in VALID_MODES:
        for arch in VALID_ARCHS:
            info = ablation_results[(arch, mode)]
            lbl = info["label"]
            accs = [info["seeds"][s][1]["acc"] * 100 for s in SEEDS]
            acc_str = f"{np.mean(accs):.2f}% ± {np.std(accs):.2f}%"
            if mode == "classification":
                aucs = [info["seeds"][s][0] for s in SEEDS]
                briers = [info["seeds"][s][1]["brier"] for s in SEEDS]
                m1_str = f"AUC {np.mean(aucs):.4f}±{np.std(aucs):.4f}"
                m2_str = f"Brier {np.mean(briers):.4f}"
            else:
                rmses = [info["seeds"][s][1]["rmse"] for s in SEEDS]
                maes = [info["seeds"][s][1]["mae"] for s in SEEDS]
                m1_str = f"RMSE {np.mean(rmses):.1f}±{np.std(rmses):.1f}"
                m2_str = f"MAE {np.mean(maes):.1f}±{np.std(maes):.1f}"
            print(f"{lbl:<34} | {acc_str:>16} | {m1_str:>18} | {m2_str:>16}")

    # 5) 输出二：假设错判损失总对比表（覆盖全部基线 + 普通 CNN + 注意力 CNN）
    print(f"\n【二、严格事前滚动验证：假设错判损失对比表（instant {first_eval_instant}~{last_eval_instant}，共 {eval_day_count} 天）】")
    cost_header = (
        f"{'方案':<34} | {'种子42 FP/FN':>12} | {'种子42损失':>10} | "
        f"{'种子7损失':>10} | {'种子123损失':>10} | {'3种子均值±标准差':>18}"
    )
    print(cost_header)
    print("-" * len(cost_header))
    for name, _, _, _, m in base_rows:
        fp_fn = f"{m['fp']} / {m['fn']}"
        print(f"{name:<34} | {fp_fn:>12} | {m['assumed_cost']:>10,.0f} | {'—':>10} | {'—':>10} | {'确定性规则':>18}")

    for mode in VALID_MODES:
        for arch in VALID_ARCHS:
            info = ablation_results[(arch, mode)]
            lbl = info["label"]
            s_dict = info["seeds"]
            m42 = s_dict[42][1]
            c_list = [s_dict[s][1]["assumed_cost"] for s in SEEDS]
            fp_fn = f"{m42['fp']} / {m42['fn']}"
            print(
                f"{lbl:<34} | {fp_fn:>12} | {c_list[0]:>10,.0f} | "
                f"{c_list[1]:>10,.0f} | {c_list[2]:>10,.0f} | {np.mean(c_list):>8,.0f} ± {np.std(c_list):<6,.0f}"
            )

    # 6) 输出三：事后实测天气对照（种子 42）
    plain_s42_auc, plain_s42_m = ablation_results[("plain_cnn", "classification")]["seeds"][42]
    attn_s42_auc, attn_s42_m = ablation_results[("attention_cnn", "classification")]["seeds"][42]
    print("\n【三、加入当日全天实测天气对照实验（种子 42，分类模式）】")
    print(
        f"  普通 CNN   : 严格事前 AUC={plain_s42_auc:.4f} (损失 {plain_s42_m['assumed_cost']:,.0f}) -> "
        f"含当日实测天气 AUC={plain_obs_auc:.4f} (损失 {plain_obs_m['assumed_cost']:,.0f})"
    )
    print(
        f"  注意力 CNN : 严格事前 AUC={attn_s42_auc:.4f} (损失 {attn_s42_m['assumed_cost']:,.0f}) -> "
        f"含当日实测天气 AUC={attn_obs_auc:.4f} (损失 {attn_obs_m['assumed_cost']:,.0f})"
    )

    # 7) 输出四：概率校准对比与时间注意力权重可解释性分析
    evaluate_calibration(samples_strict["y_cls"][eval_mask], attn_cls_s42_probs[eval_mask], "注意力CNN-分类 严格事前 (种子 42)")

    # 统计注意力模型在评估日上对过去 7 天 (t-7 ~ t-1) 的平均关注度（按工作日 vs 休息日分组）
    mean_attn_eval = np.mean(np.stack(attn_pinball_weights_list, axis=0), axis=0)  # (N_eval, L)
    eval_workday = samples_strict["workingdays"][eval_mask]
    work_attn = mean_attn_eval[eval_workday == 1].mean(axis=0)
    free_attn = mean_attn_eval[eval_workday == 0].mean(axis=0)
    overall_attn = mean_attn_eval.mean(axis=0)

    lag_labels = [f"t-{WINDOW_SIZE - i}" for i in range(WINDOW_SIZE)]
    print("\n【四、时间注意力权重可解释性分析（注意力CNN-Pinball，3 种子平均权重，均匀基准 = 14.3%）】")
    print(f"  {'历史滞后日':<10} | " + " | ".join(f"{lb:>7}" for lb in lag_labels))
    print("  " + "-" * 78)
    print(f"  {'全部评估日':<10} | " + " | ".join(f"{w:>6.1%}" for w in overall_attn))
    print(f"  {'预测工作日':<10} | " + " | ".join(f"{w:>6.1%}" for w in work_attn))
    print(f"  {'预测休息日':<10} | " + " | ".join(f"{w:>6.1%}" for w in free_attn))

    # 8) 保存逐日明细 CSV
    daily_df = pd.DataFrame(all_daily_records)
    daily_df.to_csv(DAILY_LOG_PATH, index=False, encoding="utf-8-sig")
    print(f"\n[逐日预测与注意力日志] 已保存 {len(daily_df)} 条记录至: {DAILY_LOG_PATH}")

    # 9) 绘制三联对比图（1: A/B 消融损失柱状图；2: 过去 7 天时间注意力权重图；3: 真实 vs 注意力 CNN 预测曲线）
    try:
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))

        # 子图 1：普通 CNN vs 注意力 CNN 3 种子假设错判损失消融对比
        mode_names = ["分类 (t*=0.20)", f"MSE (>{DEMAND_THRESHOLD})", f"Pinball (>{DEMAND_THRESHOLD})"]
        plain_means = [
            np.mean([ablation_results[("plain_cnn", m)]["seeds"][s][1]["assumed_cost"] for s in SEEDS])
            for m in VALID_MODES
        ]
        plain_stds = [
            np.std([ablation_results[("plain_cnn", m)]["seeds"][s][1]["assumed_cost"] for s in SEEDS])
            for m in VALID_MODES
        ]
        attn_means = [
            np.mean([ablation_results[("attention_cnn", m)]["seeds"][s][1]["assumed_cost"] for s in SEEDS])
            for m in VALID_MODES
        ]
        attn_stds = [
            np.std([ablation_results[("attention_cnn", m)]["seeds"][s][1]["assumed_cost"] for s in SEEDS])
            for m in VALID_MODES
        ]

        rule_name = f"过去{WINDOW_SIZE}天至少{RULE_MIN_HIGH_DAYS}天超{DEMAND_THRESHOLD}就雇"
        rule_cost = [m["assumed_cost"] for n, _, _, _, m in base_rows if n == rule_name][0]

        x = np.arange(len(VALID_MODES))
        width = 0.35
        b1 = axes[0].bar(x - width / 2, plain_means, width, yerr=plain_stds, capsize=5, label="普通 1D-CNN", color="#95a5a6", edgecolor="black")
        b2 = axes[0].bar(x + width / 2, attn_means, width, yerr=attn_stds, capsize=5, label="注意力 1D-CNN (改进)", color="#2ecc71", edgecolor="black")
        axes[0].axhline(rule_cost, color="#8e44ad", linestyle="--", linewidth=1.5, label=f"七日规则 ({rule_cost:,.0f})")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(mode_names)
        axes[0].set_title("A/B 消融：普通 CNN vs. 注意力 CNN 错判损失")
        axes[0].set_ylabel(f"假设错判损失 ({eval_day_count} 评估日, 3 种子均值±标准差)")
        axes[0].legend()
        axes[0].grid(axis="y", alpha=0.3)
        for bars, means_arr in [(b1, plain_means), (b2, attn_means)]:
            for idx_b, bar in enumerate(bars):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1200,
                    f"{means_arr[idx_b]:,.0f}",
                    ha="center", va="bottom", fontsize=8.5,
                )

        # 子图 2：过去 7 天 (t-7 ~ t-1) 时间注意力权重分布（工作日 vs 休息日）
        x_lag = np.arange(WINDOW_SIZE)
        w_bar = 0.36
        axes[1].bar(x_lag - w_bar / 2, work_attn * 100, w_bar, label="预测当日为工作日", color="#3498db", edgecolor="black")
        axes[1].bar(x_lag + w_bar / 2, free_attn * 100, w_bar, label="预测当日为休息日", color="#f39c12", edgecolor="black")
        axes[1].axhline(100.0 / WINDOW_SIZE, color="#7f8c8d", linestyle=":", linewidth=1.4, label=f"普通平均池化 ({100.0/WINDOW_SIZE:.1f}%)")
        axes[1].set_xticks(x_lag)
        axes[1].set_xticklabels(lag_labels)
        axes[1].set_title("时间注意力权重分布 (关注过去哪几天？)")
        axes[1].set_xlabel("历史滞后天数 (t-7 为上周同星期, t-1 为昨日)")
        axes[1].set_ylabel("平均注意力权重 (%)")
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.3)

        # 子图 3：滚动测试段真实租赁量 vs 注意力 Pinball CNN 预测走势
        eval_instants = samples_strict["instants"][eval_mask]
        axes[2].plot(eval_instants, samples_strict["y_reg"][eval_mask], label="真实租赁量 (count)", color="#1f77b4", alpha=0.72, linewidth=1.2)
        axes[2].plot(eval_instants, attn_pinball_s42_preds[eval_mask], label="注意力CNN-Pinball (种子42)", color="#e74c3c", alpha=0.88, linewidth=1.2)
        axes[2].axhline(DEMAND_THRESHOLD, color="#2c3e50", linestyle="--", linewidth=1.3, label=f"经验阈值 ({DEMAND_THRESHOLD})")
        axes[2].set_title(f"真实租赁量 vs. 注意力 CNN 预测 (instant {first_eval_instant}~{last_eval_instant})")
        axes[2].set_xlabel("日期编号 (1-based instant)")
        axes[2].set_ylabel("每日租赁量 (count)")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(PLOT_SAVE_PATH, dpi=150)
        print(f"[消融与权重对比图] 已保存至: {PLOT_SAVE_PATH}")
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
