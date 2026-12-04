"""
Pedal Bikeshare 需求预测与拖车调度决策 —— 双分支 1D-CNN (PyTorch) 详细中文注释版
数据集：pedal_bikeshare_data.csv (366 天完整年度数据)
"""

import os                                       # 用于检查数据文件是否存在
import random                                   # Python 内置随机数模块（用于固定随机种子）
import numpy as np                              # 数值计算库，处理数组和矩阵
import pandas as pd                             # 数据表格处理库，用于读取和操作 CSV 文件
import torch                                    # PyTorch 深度学习核心库
import torch.nn as nn                           # PyTorch 神经网络模块（包含卷积层、全连接层、损失函数等）
from torch.utils.data import Dataset, DataLoader  # 数据封装类与批量加载器（分批喂给模型训练）
from sklearn.preprocessing import StandardScaler  # 数据标准化工具（把特征缩放到均值0、方差1）
from sklearn.metrics import (                   # 模型评估指标工具
    accuracy_score,                             # 分类准确率
    roc_auc_score,                              # ROC-AUC 面积（衡量排序与概率区分能力）
    confusion_matrix,                           # 混淆矩阵（统计 TP, FP, FN, TN）
    mean_absolute_error,                        # 平均绝对误差 MAE（回归指标）
    mean_squared_error,                         # 均方误差 MSE（开根号即为 RMSE）
)

# ==========================================
# 1. 全局配置与超参数（新手可以直接在这里改参数做实验）
# ==========================================
DATA_PATH = "pedal_bikeshare_data.csv" if os.path.exists("pedal_bikeshare_data.csv") else r"E:\自行车\pedal_bikeshare_data.csv"  # 自动查找数据集路径
WINDOW_SIZE = 7                                 # 滑动窗口大小：用过去 7 天 (t-7 ~ t-1) 预测第 t 天
DEMAND_THRESHOLD = 6000                         # 运营经验门槛：每日需求 > 6000 辆时高频使用拖车
SEED = 42                                       # 固定随机种子，确保每次运行结果一致、可复现

# 业务错判成本设定（对应题目第 4、5 题，可替换为公司真实成本）
C_FP = 500.0                                    # 假阳性成本（误雇拖车：白花一天租车调度费）
C_FN = 2000.0                                   # 假阴性成本（漏雇拖车：无车可借导致老客户流失）

# 神经网络训练参数（针对 366 天小样本做了防过拟合设置）
N_FOLDS = 5                                     # 5 折交叉验证（把全年分成 5 份轮流做测试）
BATCH_SIZE = 32                                 # 每次梯度更新送入模型的样本数量（批大小）
EPOCHS = 120                                    # 完整遍历训练集的轮数
LR = 1.5e-3                                     # 初始学习率（步长大小，即 0.0015）
WEIGHT_DECAY = 1e-2                             # L2 权重衰减系数（正则化项，防止权重过大导致过拟合）


def set_seed(seed: int = 42):
    """固定所有随机源的种子，保证实验结果可复现"""
    random.seed(seed)                           # 固定 Python 原生随机种子
    np.random.seed(seed)                        # 固定 NumPy 随机种子
    torch.manual_seed(seed)                     # 固定 PyTorch CPU 随机种子
    if torch.cuda.is_available():               # 如果电脑有支持 CUDA 的 NVIDIA 显卡
        torch.cuda.manual_seed_all(seed)        # 同时固定所有 GPU 的随机种子


# ==========================================
# 2. 数据读取与特征工程
# ==========================================
def load_and_engineer_features(csv_path: str):
    """读取 CSV 并构造适合 1D-CNN 学习的天气与周期特征"""
    # 读取 CSV，按天编号 instant 从第 1 天到第 366 天升序排列，并重置行号
    df = pd.read_csv(csv_path).sort_values("instant").reset_index(drop=True)

    # 周期特征用 sin/cos 编码：让模型知道“12月和1月相邻”、“周日和周一相邻”
    df["mnth_sin"] = np.sin(2 * np.pi * df["mnth"] / 12.0)       # 月份正弦编码
    df["mnth_cos"] = np.cos(2 * np.pi * df["mnth"] / 12.0)       # 月份余弦编码
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7.0)  # 星期正弦编码
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7.0)  # 星期余弦编码

    # 天气状况 One-Hot（独热）编码：把 1/2/3 拆成三个 0/1 开关列，方便卷积核区分恶劣天气
    df["weather_1"] = (df["weathersit"] == 1).astype(np.float32)  # 1 = 晴朗/少云
    df["weather_2"] = (df["weathersit"] == 2).astype(np.float32)  # 2 = 阴天/薄雾
    df["weather_3"] = (df["weathersit"] == 3).astype(np.float32)  # 3 = 雨雪等恶劣天气（极强低需求信号）

    # 温度二次项：捕捉“太冷或太热都不爱骑车，气温适中骑车最多”的倒 U 形非线性关系
    df["temp_sq"] = df["temp"] ** 2

    # 当日分支特征列表（13维）：预测第 t 天早上时，这些天气预报和日历特征都是已知的
    today_cols = [
        "temp", "temp_sq", "hum", "windspeed",  # 温度、温度平方、湿度、风速
        "holiday", "workingday",                # 是否节假日、是否工作日
        "weather_1", "weather_2", "weather_3",  # 天气状况独热特征
        "mnth_sin", "mnth_cos",                 # 月份周期特征
        "weekday_sin", "weekday_cos",           # 星期周期特征
    ]

    # 历史时序分支特征列表（14维）：过去 7 天不仅知道天气日历，还知道已经发生的真实需求量 count
    seq_cols = today_cols + ["count"]

    return df, today_cols, seq_cols             # 返回处理后的表格及两路特征列名


def build_samples(df: pd.DataFrame, today_cols: list, seq_cols: list, window_size: int):
    """按滑动窗口把表格数据改造成双分支 1D-CNN 的输入与标签（零未来信息泄露）"""
    seq_mat = df[seq_cols].values.astype(np.float32)      # 提取历史通道特征矩阵，形状 (366, 14)
    today_mat = df[today_cols].values.astype(np.float32)  # 提取当日特征矩阵，形状 (366, 13)
    counts = df["count"].values.astype(np.float32)        # 提取每日真实需求量数组，形状 (366,)

    X_seq, X_today, y_reg, y_cls, day_idx = [], [], [], [], []  # 初始化容器列表
    for t in range(window_size, len(df)):                 # 从第 8 天（索引 7）开始，确保前面有满 7 天历史
        X_seq.append(seq_mat[t - window_size : t])        # 取第 t-7 ~ t-1 天（不含第 t 天），形状 (7, 14)
        X_today.append(today_mat[t])                      # 取第 t 天当天的天气与日历特征，形状 (13,)
        y_reg.append(counts[t])                           # 回归标签：第 t 天的真实骑行量
        y_cls.append(1.0 if counts[t] > DEMAND_THRESHOLD else 0.0)  # 分类标签：>6000 记为 1，否则记为 0
        day_idx.append(t)                                 # 记录该样本对应的原始日期索引

    return (
        np.array(X_seq, dtype=np.float32),                # 历史序列张量，形状 (359, 7, 14)
        np.array(X_today, dtype=np.float32),              # 当日特征矩阵，形状 (359, 13)
        np.array(y_reg, dtype=np.float32),                # 回归标签数组，形状 (359,)
        np.array(y_cls, dtype=np.float32),                # 分类标签数组，形状 (359,)
        np.array(day_idx, dtype=np.int64),                # 日期索引数组，形状 (359,)
    )


def make_seasonal_block_folds(n_samples: int, n_folds: int = 5, block_size: int = 14):
    """按 14 天（两周）切块并轮流分配到 5 折，确保每折验证集均匀覆盖春夏秋冬四季"""
    block_ids = np.arange(n_samples) // block_size        # 每连续 14 天编为同一个块号：0,0..,1,1..,2,2..
    fold_ids = block_ids % n_folds                        # 对 5 取余，把不同季节的块均匀分进 0~4 折
    return fold_ids                                       # 返回每个样本所属的验证折编号


class BikeshareDualDataset(Dataset):
    """PyTorch 自定义数据集类，负责把 NumPy 数组包装成模型可读的 Tensor"""
    def __init__(self, X_seq, X_today, y):
        # PyTorch 的 Conv1d 要求输入形状为 (样本数, 通道数 C, 时间步 L)
        # 原 X_seq 形状是 (N, 7, 14)，用 transpose(0, 2, 1) 转置成 (N, 14, 7)
        self.X_seq = torch.tensor(np.transpose(X_seq, (0, 2, 1)), dtype=torch.float32)
        self.X_today = torch.tensor(X_today, dtype=torch.float32)  # 当日特征 Tensor，形状 (N, 13)
        self.y = torch.tensor(y, dtype=torch.float32)              # 标签 Tensor，形状 (N,)

    def __len__(self):
        return len(self.y)                                         # 返回样本总数

    def __getitem__(self, idx):
        return self.X_seq[idx], self.X_today[idx], self.y[idx]     # 按索引返回单条样本


# ==========================================
# 3. 双分支 1D-CNN 神经网络结构定义
# ==========================================
class DualBranchBikeshareCNN(nn.Module):
    def __init__(self, seq_channels: int, today_dim: int):
        super().__init__()                                         # 初始化 PyTorch 父类 nn.Module

        # 【分支 1：1D-CNN 时序卷积分支】—— 看过去 7 天，提取需求惯性与天气变化趋势
        self.cnn_branch = nn.Sequential(
            # 第 1 层一维卷积：输入 14 通道，输出 24 通道，卷积核宽 3（每次看连续 3 天），padding=1 保持长度不变
            nn.Conv1d(in_channels=seq_channels, out_channels=24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),                                    # 批归一化：加速收敛并稳定梯度
            nn.ReLU(),                                             # 非线性激活函数（负数置0，正数保留）
            nn.Dropout(0.2),                                       # 随机丢弃 20% 神经元，防止小样本过拟合
            # 第 2 层一维卷积：进一步提取高层时序组合特征，通道 24 -> 32
            nn.Conv1d(in_channels=24, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),                                    # 批归一化
            nn.ReLU(),                                             # ReLU 激活
            nn.AdaptiveAvgPool1d(1),                               # 全局平均池化：把 7 天汇总成 1 个值，形状 (B, 32, 1)
            nn.Flatten(),                                          # 展平为一维向量，形状变为 (B, 32)
        )

        # 【分支 2：当日天气预报分支】—— 看今天天气，直接捕捉突发暴雨/降温等当日突变
        self.today_branch = nn.Sequential(
            nn.Linear(today_dim, 24),                              # 全连接层：13 维当日特征 -> 24 维隐层表示
            nn.BatchNorm1d(24),                                    # 批归一化
            nn.ReLU(),                                             # ReLU 激活
            nn.Dropout(0.2),                                       # 随机丢弃 20% 防止过拟合
        )

        # 【融合预测头】—— 把两路信息拼接起来做最终判断
        self.head = nn.Sequential(
            nn.Linear(32 + 24, 24),                                # 拼接后维度 32+24=56 -> 压缩到 24 维
            nn.ReLU(),                                             # ReLU 激活
            nn.Dropout(0.25),                                      # 随机丢弃 25% 进一步防过拟合
            nn.Linear(24, 1),                                      # 最终输出 1 个标量（分类 logit 或 回归需求量）
        )

    def forward(self, x_seq, x_today):
        """定义前向传播过程：数据如何从输入流向输出"""
        h_seq = self.cnn_branch(x_seq)                             # 左路：提取过去 7 天时序特征 (B, 32)
        h_today = self.today_branch(x_today)                       # 右路：提取当日天气特征 (B, 24)
        fused = torch.cat([h_seq, h_today], dim=1)                 # 沿特征维度拼接两路向量 -> (B, 56)
        return self.head(fused).squeeze(-1)                        # 输出预测值并去掉多余的最后一维 -> (B,)


class PinballLoss(nn.Module):
    """自定义非对称分位数损失（Pinball Loss），专门用于代价敏感回归（对应问题 5）"""
    def __init__(self, quantile: float = 0.8):
        super().__init__()
        self.q = quantile                                          # 目标分位数 alpha = C_FN / (C_FP + C_FN)

    def forward(self, y_pred, y_true):
        err = y_true - y_pred                                      # 计算误差：真实值 - 预测值（低估时 err > 0）
        # 当低估需求 (err > 0) 时乘以较大的 q (0.8)；当高估需求 (err < 0) 时乘以较小的 1-q (0.2)
        return torch.mean(torch.maximum(self.q * err, (self.q - 1.0) * err))


# ==========================================
# 4. 标准化、评估指标与 5 折交叉验证主流程
# ==========================================
def standardize_fold(X_seq_tr, X_today_tr, X_seq_va, X_today_va):
    """仅用训练集计算均值和标准差，再同步缩放训练集和验证集，严格杜绝数据泄露"""
    n_tr, L, C_seq = X_seq_tr.shape                                # 读取训练集形状 (样本数, 7, 14)
    n_va = X_seq_va.shape[0]                                       # 读取验证集样本数

    seq_scaler = StandardScaler()                                  # 创建历史序列标准化器
    # 先展平为二维 (N*7, 14) 做 fit_transform，再还原回三维 (N, 7, 14)
    X_seq_tr_s = seq_scaler.fit_transform(X_seq_tr.reshape(-1, C_seq)).reshape(n_tr, L, C_seq)
    # 验证集只能调用 transform（复用训练集的均值和方差，绝不能重新 fit）
    X_seq_va_s = seq_scaler.transform(X_seq_va.reshape(-1, C_seq)).reshape(n_va, L, C_seq)

    today_scaler = StandardScaler()                                # 创建当日特征标准化器
    X_today_tr_s = today_scaler.fit_transform(X_today_tr)          # 训练集拟合+缩放
    X_today_va_s = today_scaler.transform(X_today_va)              # 验证集仅缩放

    return X_seq_tr_s, X_today_tr_s, X_seq_va_s, X_today_va_s      # 返回标准化后的数据


def evaluate_business_cost(y_true_bin, y_pred_bin, title: str):
    """根据真实标签和雇车决策，计算混淆矩阵、准确率、高需求召回率以及全年总业务成本"""
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()  # 拆出真阴、假阳(误雇)、假阴(漏雇)、真阳
    acc = accuracy_score(y_true_bin, y_pred_bin)                   # 计算整体准确率
    recall = tp / (tp + fn + 1e-9)                                 # 计算高需求日召回率（抓住了多少高需求日）
    total_cost = fp * C_FP + fn * C_FN                             # 总业务成本 = 误雇次数*C_FP + 漏雇次数*C_FN
    print(
        f"[{title}] Acc={acc:.3f} | Recall(高需求召回)={recall:.3f} | "
        f"TP={tp}, FP={fp}, FN={fn}, TN={tn} | 全年总业务成本={total_cost:,.0f}"
    )
    return total_cost                                              # 返回全年总成本


def run_cv_experiment(mode: str = "classification"):
    """
    执行 5 折季节分块交叉验证：
      - mode='classification'    ：二分类 1D-CNN（预测高需求概率）
      - mode='regression_mse'    ：标准回归 1D-CNN（MSE 均方误差损失）
      - mode='regression_pinball'：代价敏感分位数回归 1D-CNN（Pinball 非对称损失）
    """
    set_seed(SEED)                                                 # 每种模式前重置随机种子，保证公平对比
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先用 GPU，没有则用 CPU

    df, today_cols, seq_cols = load_and_engineer_features(DATA_PATH)       # 1. 读取数据与特征工程
    X_seq, X_today, y_reg, y_cls, day_idx = build_samples(df, today_cols, seq_cols, WINDOW_SIZE)  # 2. 构造窗口样本
    fold_ids = make_seasonal_block_folds(len(y_cls), n_folds=N_FOLDS, block_size=14)              # 3. 分配 5 个季节分块折

    oof_preds = np.zeros(len(y_cls), dtype=np.float32)             # 存放每一天作为“验证样本”时的预测结果 (Out-of-Fold)

    for fold in range(N_FOLDS):                                    # 依次循环第 0 ~ 4 折
        val_mask = fold_ids == fold                                # 选出当前折的验证集掩码
        val_days = set(day_idx[val_mask])                          # 收集验证集覆盖的所有日期编号

        # Embargo 隔离带：训练集中剔除与验证集时间距离 < 7 天的样本，彻底防止 7 天滑动窗口重叠泄露
        train_mask = np.zeros(len(y_cls), dtype=bool)
        for i, d in enumerate(day_idx):
            if val_mask[i]:                                        # 验证集自身不进训练集
                continue
            if all(abs(int(d) - vd) >= WINDOW_SIZE for vd in val_days):  # 距离所有验证日都 >= 7 天才允许入训练
                train_mask[i] = True

        # 对当前折做防泄露标准化
        X_seq_tr, X_today_tr, X_seq_va, X_today_va = standardize_fold(
            X_seq[train_mask], X_today[train_mask], X_seq[val_mask], X_today[val_mask]
        )

        # 根据运行模式选择对应标签和损失函数
        if mode == "classification":
            y_tr, y_va = y_cls[train_mask], y_cls[val_mask]        # 使用 0/1 二分类标签
            criterion = nn.BCEWithLogitsLoss()                     # 内置 Sigmoid 的二元交叉熵损失（数值更稳定）
            y_scale = 1.0                                          # 分类标签无需缩放
        else:
            y_scale = 1000.0                                       # 回归需求量除以 1000（如 6500 -> 6.5），让梯度更平稳
            y_tr, y_va = y_reg[train_mask] / y_scale, y_reg[val_mask] / y_scale
            if mode == "regression_mse":
                criterion = nn.MSELoss()                           # 对称均方误差损失
            else:
                alpha = C_FN / (C_FP + C_FN)                       # 理论最优分位数（500与2000时 alpha=0.80）
                criterion = PinballLoss(quantile=alpha)            # 非对称分位数损失

        # 构建训练集 DataLoader（shuffle=True 每轮打乱顺序；若最后一批只剩 1 条则丢弃，避免 BatchNorm 报错）
        train_loader = DataLoader(
            BikeshareDualDataset(X_seq_tr, X_today_tr, y_tr),
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=(len(y_tr) % BATCH_SIZE == 1),
        )
        # 构建验证集 DataLoader（验证时不打乱顺序）
        val_loader = DataLoader(
            BikeshareDualDataset(X_seq_va, X_today_va, y_va),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        # 实例化双分支 1D-CNN 模型并送到设备（CPU 或 GPU）
        model = DualBranchBikeshareCNN(seq_channels=len(seq_cols), today_dim=len(today_cols)).to(device)
        # 使用 AdamW 优化器（带 L2 权重衰减正则化）
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        # 余弦退火学习率调度器：训练后期平滑降低学习率，让收敛更稳定
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        best_val_loss = float("inf")                               # 记录当前折验证集最低损失
        best_val_out = None                                        # 保存最低损失对应的验证集预测输出

        for _ in range(EPOCHS):                                    # 开始迭代训练 EPOCHS 轮
            model.train()                                          # 切换到训练模式（启用 Dropout 和 BatchNorm 更新）
            for bx_seq, bx_today, by in train_loader:              # 每次取出一个 batch（最多 32 条样本）
                bx_seq, bx_today, by = bx_seq.to(device), bx_today.to(device), by.to(device)
                optimizer.zero_grad()                              # 1. 清空上一轮残留的梯度
                out = model(bx_seq, bx_today)                      # 2. 前向传播得到预测输出
                loss = criterion(out, by)                          # 3. 计算损失值
                loss.backward()                                    # 4. 反向传播计算每个参数的梯度
                optimizer.step()                                   # 5. 优化器根据梯度更新网络权重
            scheduler.step()                                       # 每轮结束后按余弦曲线更新学习率

            # 在验证集上评估当前轮次的表现
            model.eval()                                           # 切换到评估模式（关闭 Dropout，固定 BatchNorm）
            val_losses, val_outs = [], []
            with torch.no_grad():                                  # 验证阶段不计算梯度，省内存且提速
                for bx_seq, bx_today, by in val_loader:
                    bx_seq, bx_today, by = bx_seq.to(device), bx_today.to(device), by.to(device)
                    out = model(bx_seq, bx_today)                  # 验证集前向预测
                    val_losses.append(criterion(out, by).item() * len(by))  # 累加批次总损失
                    val_outs.append(out.cpu().numpy())             # 收集预测结果并转回 NumPy 数组

            mean_val_loss = sum(val_losses) / val_mask.sum()       # 计算当前验证集平均损失
            if mean_val_loss < best_val_loss:                      # 如果创下验证损失新低，就保留这轮的预测结果
                best_val_loss = mean_val_loss
                best_val_out = np.concatenate(val_outs)

        # 将当前折验证集的最优预测填回全年 OOF 数组中
        if mode == "classification":
            oof_preds[val_mask] = 1.0 / (1.0 + np.exp(-best_val_out))  # 用 Sigmoid 公式把 logit 转成 0~1 概率
        else:
            oof_preds[val_mask] = best_val_out * y_scale               # 回归结果乘回 1000 恢复真实单车数量量纲

    # 打印整年 359 个有效预测日的汇总评估指标
    print("=" * 80)
    if mode == "classification":
        auc = roc_auc_score(y_cls, oof_preds)                      # 计算全局 ROC-AUC
        opt_t = C_FP / (C_FP + C_FN)                               # 计算理论最优成本阈值（500/2500 = 0.20）
        print(f"【二分类 双分支 1D-CNN】5 折季节分块 CV | ROC-AUC = {auc:.4f}")
        evaluate_business_cost(y_cls, (oof_preds > 0.5).astype(int), "默认阈值 t=0.500")
        evaluate_business_cost(y_cls, (oof_preds > opt_t).astype(int), f"成本最优阈值 t*={opt_t:.3f}")
    else:
        rmse = np.sqrt(mean_squared_error(y_reg, oof_preds))       # 计算均方根误差 RMSE
        mae = mean_absolute_error(y_reg, oof_preds)                # 计算平均绝对误差 MAE
        label = "MSE 回归 1D-CNN" if mode == "regression_mse" else f"Pinball 分位数回归 1D-CNN (alpha={C_FN/(C_FP+C_FN):.2f})"
        print(f"【{label}】5 折季节分块 CV | RMSE = {rmse:.1f} | MAE = {mae:.1f}")
        evaluate_business_cost(y_cls, (oof_preds > DEMAND_THRESHOLD).astype(int), f"{label} (阈值 6000)")

    return oof_preds, y_cls, y_reg                                 # 返回预测结果及真实标签供画图使用


# ==========================================
# 5. 程序主入口：依次运行 3 种方案并绘图对比
# ==========================================
if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):                              # 运行前检查数据文件是否在当前工作目录
        raise FileNotFoundError(f"未找到数据文件：{DATA_PATH}")

    print(f"加载数据：{DATA_PATH} | 设定成本：C_FP={C_FP}, C_FN={C_FN}\n")
    probs_cls, y_cls, y_reg = run_cv_experiment("classification")      # 方案 1：二分类 1D-CNN
    pred_mse, _, _ = run_cv_experiment("regression_mse")             # 方案 2：标准 MSE 回归 1D-CNN
    pred_pinball, _, _ = run_cv_experiment("regression_pinball")     # 方案 3：代价敏感 Pinball 回归 1D-CNN

    # 在 Spyder 右上角 Plots 面板中自动绘制结果对比图
    try:
        import matplotlib.pyplot as plt                            # 导入画图库

        # 设置中文字体，防止 Windows 环境下图表标题出现中文乱码/方块
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False                 # 解决负号 '-' 显示异常的问题

        opt_t = C_FP / (C_FP + C_FN)                               # 理论最优概率阈值
        names = [                                                  # 柱状图横轴标签
            "分类 1D-CNN\n(阈值 0.5)",
            f"分类 1D-CNN\n(最优阈值 {opt_t:.2f})",
            "MSE 回归\n1D-CNN",
            "Pinball 回归\n1D-CNN",
        ]
        preds_list = [                                             # 4 种策略的最终 0/1 雇车决策
            (probs_cls > 0.5).astype(int),
            (probs_cls > opt_t).astype(int),
            (pred_mse > DEMAND_THRESHOLD).astype(int),
            (pred_pinball > DEMAND_THRESHOLD).astype(int),
        ]
        costs = []                                                 # 计算每种策略的全年总成本
        for p in preds_list:
            _, fp, fn, _ = confusion_matrix(y_cls, p).ravel()
            costs.append(fp * C_FP + fn * C_FN)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))          # 创建 1 行 2 列画布

        # 左图：4 种决策方案的全年总业务成本柱状图
        bars = axes[0].bar(names, costs, color=["#7f8c8d", "#2ecc71", "#3498db", "#e67e22"], edgecolor="black")
        axes[0].set_title("各 1D-CNN 方案全年总业务成本对比")
        axes[0].set_ylabel("总业务成本")
        axes[0].grid(axis="y", alpha=0.3)
        for b in bars:                                             # 在每个柱子上方标注具体金额
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h, f"{h:,.0f}", ha="center", va="bottom")

        # 右图：全年 359 天真实需求量 vs. 1D-CNN 预测曲线
        days = np.arange(WINDOW_SIZE, WINDOW_SIZE + len(y_reg))    # 横轴：第 7 ~ 365 天
        axes[1].plot(days, y_reg, label="真实需求量", alpha=0.75)
        axes[1].plot(days, pred_mse, label="1D-CNN 预测 (MSE)", alpha=0.85)
        axes[1].axhline(DEMAND_THRESHOLD, color="red", linestyle="--", label="拖车阈值 (6000)")
        axes[1].set_title("真实需求量 vs. 1D-CNN 预测走势")
        axes[1].set_xlabel("天数 (instant)")
        axes[1].set_ylabel("每日需求量 (count)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()                                         # 自动调整子图间距避免文字重叠
        plt.show()                                                 # 弹出/显示图表
    except ImportError:
        print("\n提示：未安装 matplotlib，跳过画图（可执行 pip install matplotlib 安装）。")
