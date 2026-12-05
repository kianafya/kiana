"""Pedal Bikeshare 双分支 CNN 与按时间向前的调度评估。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from numbers import Integral, Real
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


DATA_PATH = Path(__file__).resolve().with_name("pedal_bikeshare_data.csv")
_CSV_READ_LOCK = Lock()
REQUIRED_COLUMNS = (
    "instant", "mnth", "holiday", "weekday", "workingday",
    "weathersit", "temp", "hum", "windspeed", "count",
)
CALENDAR_COLUMNS = (
    "holiday", "workingday", "mnth_sin", "mnth_cos", "weekday_sin", "weekday_cos",
)
WEATHER_COLUMNS = (
    "temp", "temp_sq", "hum", "windspeed", "weather_1", "weather_2", "weather_3", "weather_4",
)
HISTORY_COLUMNS = (*CALENDAR_COLUMNS, *WEATHER_COLUMNS, "count")
MODES = ("classification", "regression_mse", "regression_pinball")
DEMAND_SCALE = 1000.0


@dataclass(frozen=True)
class ExperimentConfig:
    window_size: int = 7
    initial_train_days: int = 112
    n_folds: int = 5
    demand_threshold: float = 6000
    false_positive_cost: float = 500.0
    false_negative_cost: float = 2000.0
    batch_size: int = 32
    epochs: int = 120
    seed: int = 42
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-2

    def __post_init__(self):
        for name, minimum in (
            ("window_size", 1), ("initial_train_days", 1), ("n_folds", 1),
            ("batch_size", 2), ("epochs", 1), ("seed", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
            object.__setattr__(self, name, int(value))
        if self.initial_train_days - self.window_size < 2:
            raise ValueError("首段训练须在历史窗口之外至少保留两个训练样本")
        if self.seed >= 2**32:
            raise ValueError("seed 必须小于 2**32")

        for name in ("demand_threshold", "weight_decay", "learning_rate",
                     "false_positive_cost", "false_negative_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} 必须是有限数值")
            try:
                numeric = float(value)
            except OverflowError as error:
                raise ValueError(f"{name} 超出浮点表示范围") from error
            if not math.isfinite(numeric):
                raise ValueError(f"{name} 必须是有限数值")
            object.__setattr__(self, name, numeric)
        if self.demand_threshold < 0 or self.weight_decay < 0 or self.learning_rate <= 0:
            raise ValueError("需求阈值和权重衰减须非负，学习率须为正")
        if self.false_positive_cost <= 0 or self.false_negative_cost <= 0:
            raise ValueError("误雇与漏雇成本均须为正，才能定义内部决策阈值和分位数")
        if not math.isfinite(self.false_positive_cost + self.false_negative_cost):
            raise ValueError("两种成本的总和须有限")
        if not (0 < self.cost_threshold < 1 and 0 < self.quantile < 1):
            raise ValueError("两种成本的比值超出可表示内部阈值和分位数的范围")

    @property
    def cost_threshold(self):
        return self.false_positive_cost / (self.false_positive_cost + self.false_negative_cost)

    @property
    def quantile(self):
        return self.false_negative_cost / (self.false_positive_cost + self.false_negative_cost)


DEFAULT_CONFIG = ExperimentConfig()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_and_engineer_features(csv_path):
    """读取按日排序的 CSV，当日分支仅包含预测前已知的日历。"""
    try:
        # 将表头和字段按原文读取，逐条核对记录宽度后再转换数值。
        with _CSV_READ_LOCK:
            field_limit = csv.field_size_limit()
            try:
                # Python 解析器默认上限为 131072 字符，这里保留长可选字段的兼容性。
                csv.field_size_limit(max(field_limit, 2**31 - 1))
                raw = pd.read_csv(
                    csv_path, header=None, engine="python", encoding="utf-8-sig",
                    dtype=str, keep_default_na=False,
                )
            finally:
                csv.field_size_limit(field_limit)
    except pd.errors.EmptyDataError as error:
        raise ValueError("CSV 没有表头或数据") from error
    except pd.errors.ParserError as error:
        raise ValueError("CSV 解析失败，请检查引号、字段长度和数据行字段数") from error
    if raw.isna().to_numpy().any():
        raise ValueError("CSV 数据行的字段数须与表头一致")
    columns = pd.Index(raw.iloc[0].tolist())
    if not columns.is_unique:
        raise ValueError("CSV 表头含有重复列名")
    df = raw.iloc[1:].set_axis(columns, axis=1)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必填列 {', '.join(missing)}")
    if df.empty:
        raise ValueError("CSV 没有数据行")

    for column in REQUIRED_COLUMNS:
        try:
            values = pd.to_numeric(df[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"CSV 列 {column} 含有非数值") from error
        if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"CSV 列 {column} 含有缺失值或非有限数值")
        df[column] = values

    df = df.sort_values("instant").reset_index(drop=True)
    instants = [int(value) for value in df["instant"]]
    if (
        any(integer != value for integer, value in zip(instants, df["instant"]))
        or any(not -(2**63) <= instant < 2**63 for instant in instants)
        or any(right - left != 1 for left, right in zip(instants, instants[1:]))
    ):
        raise ValueError("instant 必须是唯一、连续的整数日编号")
    df["instant"] = np.asarray(instants, dtype=np.int64)

    for column, accepted in (
        ("mnth", range(1, 13)), ("weekday", range(7)), ("holiday", (0, 1)),
        ("workingday", (0, 1)), ("weathersit", range(1, 5)),
    ):
        if not df[column].isin(accepted).all():
            raise ValueError(f"CSV 列 {column} 含有超出允许范围的值")
    if (df["count"] < 0).any():
        raise ValueError("count 须为非负租赁次数")

    for name, period in (("mnth", 12), ("weekday", 7)):
        angle = 2 * np.pi * df[name] / period
        df[f"{name}_sin"] = np.sin(angle)
        df[f"{name}_cos"] = np.cos(angle)
    for value in range(1, 5):
        df[f"weather_{value}"] = (df["weathersit"] == value).astype(np.float32)
    df["temp_sq"] = df["temp"].astype(float) ** 2

    return df, list(CALENDAR_COLUMNS), list(HISTORY_COLUMNS)


def build_samples(df, today_cols, seq_cols, window_size, demand_threshold=DEFAULT_CONFIG.demand_threshold):
    """对每个目标日使用此前的连续历史，并保留其真实 instant。"""
    if isinstance(window_size, bool) or not isinstance(window_size, Integral) or not 1 <= window_size < len(df):
        raise ValueError("数据天数必须大于正整数历史窗口 window_size")

    with np.errstate(over="ignore", invalid="ignore"):
        history = df[seq_cols].to_numpy(dtype=np.float32)
        calendar = df[today_cols].to_numpy(dtype=np.float32)
        counts = df["count"].to_numpy(dtype=np.float64)
    if not np.isfinite(history).all() or not np.isfinite(calendar).all() or not np.isfinite(counts).all():
        raise ValueError("模型输入包含缺失值或超出浮点表示范围")

    X_seq = np.stack([history[t - window_size:t] for t in range(window_size, len(df))])
    targets = counts[window_size:]
    labels = (targets > demand_threshold).astype(np.float32)
    return X_seq, calendar[window_size:], targets, labels, df["instant"].to_numpy()[window_size:]


def make_forward_folds(n_samples, initial_train_size, n_folds):
    """连续测试段逐段向前，训练范围扩展至该段的前一天。"""
    if not all(isinstance(value, Integral) and not isinstance(value, bool)
               for value in (n_samples, initial_train_size, n_folds)):
        raise ValueError("样本量、首段训练样本数和测试段数必须是整数")
    n_samples, initial_train_size, n_folds = map(int, (n_samples, initial_train_size, n_folds))
    if initial_train_size < 2 or n_folds < 1 or n_samples - initial_train_size < n_folds:
        raise ValueError("数据不足以构造指定数量的非空测试段和至少两个首段训练样本")
    tests = np.array_split(np.arange(initial_train_size, n_samples), n_folds)
    return [(np.arange(test[0]), test) for test in tests]


class BikeshareDualDataset(Dataset):
    """Conv1d 的输入按样本、通道、时间步排列。"""

    def __init__(self, X_seq, X_today, y):
        self.X_seq = torch.tensor(X_seq.transpose(0, 2, 1), dtype=torch.float32)
        self.X_today = torch.tensor(X_today, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.X_seq[index], self.X_today[index], self.y[index]


class DualBranchBikeshareCNN(nn.Module):
    """用卷积提取历史特征，再与星期、月份和工作日等日历特征融合。"""

    def __init__(self, seq_channels, today_dim):
        super().__init__()
        self.cnn_branch = nn.Sequential(
            nn.Conv1d(seq_channels, 24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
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

    def forward(self, x_seq, x_today):
        features = torch.cat((self.cnn_branch(x_seq), self.today_branch(x_today)), dim=1)
        return self.head(features).squeeze(-1)


class PinballLoss(nn.Module):
    def __init__(self, quantile=0.8, *, overprediction_weight=None):
        super().__init__()
        self.q = quantile
        self.overprediction_weight = (
            1 - quantile if overprediction_weight is None else overprediction_weight
        )

    def forward(self, y_pred, y_true):
        residual = y_true - y_pred
        return torch.maximum(self.q * residual, -self.overprediction_weight * residual).mean()


def standardize_fold(X_seq_tr, X_today_tr, X_seq_test, X_today_test):
    """标准化器仅用训练的特征拟合，同样的变换应用至测试特征。"""
    channels = X_seq_tr.shape[-1]
    seq_scaler = StandardScaler()
    today_scaler = StandardScaler()
    return (
        seq_scaler.fit_transform(X_seq_tr.reshape(-1, channels)).reshape(X_seq_tr.shape),
        today_scaler.fit_transform(X_today_tr),
        seq_scaler.transform(X_seq_test.reshape(-1, channels)).reshape(X_seq_test.shape),
        today_scaler.transform(X_today_test),
    )


def _predict_fold(X_seq_tr, X_today_tr, y_tr, X_seq_test, X_today_test, mode, config, device):
    if len(y_tr) < 2:
        raise ValueError("每个测试段之前至少需要两个训练样本")
    X_seq_tr, X_today_tr, X_seq_test, X_today_test = standardize_fold(
        X_seq_tr, X_today_tr, X_seq_test, X_today_test
    )
    return _fit_and_predict(X_seq_tr, X_today_tr, y_tr, X_seq_test, X_today_test, mode, config, device)


def _fit_and_predict(
    X_seq_tr, X_today_tr, y_tr, X_seq_test, X_today_test, mode, config, device,
    *, model=None, batch_generator=None, capture_attention=False,
):
    """Fit on a prepared training segment and predict its paired, standardized test segment."""
    if mode == "classification":
        criterion = nn.BCEWithLogitsLoss()
    elif mode == "regression_mse":
        criterion = nn.MSELoss()
    else:
        criterion = PinballLoss(config.quantile, overprediction_weight=config.cost_threshold)

    training = BikeshareDualDataset(X_seq_tr, X_today_tr, y_tr)
    loader = DataLoader(
        training, batch_size=config.batch_size, shuffle=True,
        drop_last=(len(training) % config.batch_size == 1), generator=batch_generator,
    )
    if model is None:
        model = DualBranchBikeshareCNN(X_seq_tr.shape[-1], X_today_tr.shape[-1])
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    model.train()
    for _ in range(config.epochs):
        for batch_seq, batch_today, batch_y in loader:
            optimizer.zero_grad()
            prediction = model(batch_seq.to(device), batch_today.to(device))
            loss = criterion(prediction, batch_y.to(device))
            if not torch.isfinite(loss).item():
                raise ValueError(f"模式 {mode} 的训练损失超出有限数值范围")
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        seq_tensor = torch.tensor(X_seq_test.transpose(0, 2, 1), dtype=torch.float32, device=device)
        today_tensor = torch.tensor(X_today_test, dtype=torch.float32, device=device)
        if capture_attention:
            prediction, weights = model(seq_tensor, today_tensor, return_attn=True)
        else:
            prediction = model(seq_tensor, today_tensor)
        if not torch.isfinite(prediction).all().item():
            raise ValueError(f"模式 {mode} 产生了非有限的预测值")
        if mode == "classification":
            prediction = prediction.sigmoid()
        else:
            prediction = (prediction * DEMAND_SCALE).clamp_min(0)
    values = prediction.cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"模式 {mode} 产生了非有限的预测值")
    if capture_attention:
        return values, weights.cpu().numpy()
    return values


def _prepare(data_path, config):
    df, today_cols, seq_cols = load_and_engineer_features(data_path)
    samples = build_samples(df, today_cols, seq_cols, config.window_size, config.demand_threshold)
    initial_train_size = config.initial_train_days - config.window_size
    folds = make_forward_folds(len(samples[-1]), initial_train_size, config.n_folds)
    return df, samples, folds


def _walk_forward(mode, samples, folds, config, device):
    set_seed(config.seed)
    history, calendar, counts, labels, _ = samples
    targets = labels if mode == "classification" else counts / DEMAND_SCALE
    outputs = []
    for training, testing in folds:
        outputs.append(_predict_fold(
            history[training], calendar[training], targets[training],
            history[testing], calendar[testing], mode, config, device,
        ))
    return np.concatenate(outputs).astype(np.float64, copy=False)


def run_cv_experiment(mode="classification", *, data_path=DATA_PATH, config=DEFAULT_CONFIG, device="cpu"):
    """返回测试日期顺序的预测、分类标签和真实租赁量。"""
    if mode not in MODES:
        raise ValueError(f"未知模式 {mode!r}，允许的模式为 {', '.join(MODES)}")
    _, samples, folds = _prepare(data_path, config)
    prediction = _walk_forward(mode, samples, folds, config, device)
    start = folds[0][1][0]
    return prediction, samples[3][start:], samples[2][start:]


def _score_decision(actual, hire, config):
    tn, fp, fn, tp = confusion_matrix(actual, hire, labels=[False, True]).ravel()
    per_day_cost = np.where(
        actual & ~hire, config.false_negative_cost,
        np.where(~actual & hire, config.false_positive_cost, 0.0),
    )
    try:
        total_cost = math.fsum(per_day_cost)
    except OverflowError as error:
        raise ValueError("样本期错判总成本超出浮点表示范围") from error
    return per_day_cost, {
        "n_days": len(actual),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(actual),
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "cost": total_cost,
    }


def _probability_metrics(actual, scores):
    auc = roc_auc_score(actual, scores) if actual.any() and not actual.all() else np.nan
    return {"roc_auc": auc, "brier_score": np.mean(np.square(actual - scores))}


def _regression_metrics(counts, prediction):
    residual = counts - prediction
    return {"rmse": np.sqrt(np.mean(np.square(residual))), "mae": np.mean(np.abs(residual))}


def _pinball_metrics(counts, prediction, config):
    residual = counts - prediction
    return _regression_metrics(counts, prediction) | {
        "pinball_loss": np.maximum(config.quantile * residual, -config.cost_threshold * residual).mean(),
        "quantile_coverage": (counts <= prediction).mean(),
    }


def run_experiments(data_path=DATA_PATH, *, config=DEFAULT_CONFIG, device="cpu"):
    """运行三种模型和历史基线，返回逐日预测与指标。"""
    df, samples, folds = _prepare(data_path, config)
    _, _, counts, labels, instants = samples
    training_end = folds[0][1][0]
    counts = counts[training_end:]
    actual = labels[training_end:].astype(bool)
    past_frequency = df["count"].gt(config.demand_threshold).shift().rolling(config.window_size).mean()
    frequency = past_frequency.to_numpy()[config.initial_train_days:]
    probability, mse, pinball = (
        _walk_forward(mode, samples, folds, config, device) for mode in MODES
    )

    daily = pd.DataFrame({
        "instant": instants[training_end:],
        "fold": np.repeat(np.arange(1, len(folds) + 1), [len(test) for _, test in folds]),
        "count": counts,
        "high_demand": actual.astype(int),
        "prob_high_demand": probability,
        "history_high_demand_rate": frequency,
        "mse_demand": mse,
        "pinball_demand": pinball,
    })
    cls_metrics = _probability_metrics(actual, probability)
    strategies = (
        ("history", frequency > config.cost_threshold, _probability_metrics(actual, frequency)),
        ("classification_default", probability > 0.5, cls_metrics),
        ("classification_cost", probability > config.cost_threshold, cls_metrics),
        ("mse", mse > config.demand_threshold, _regression_metrics(counts, mse)),
        ("pinball", pinball > config.demand_threshold, _pinball_metrics(counts, pinball, config)),
    )
    summaries = []
    for strategy, hire, extra_metrics in strategies:
        costs, metrics = _score_decision(actual, hire, config)
        daily[f"hire_{strategy}"] = hire.astype(int)
        daily[f"cost_{strategy}"] = costs
        summaries.append({"strategy": strategy, **metrics, **extra_metrics})

    columns = [
        "strategy", "n_days", "tp", "fp", "fn", "tn", "accuracy", "recall", "cost",
        "roc_auc", "brier_score", "rmse", "mae", "pinball_loss", "quantile_coverage",
    ]
    return daily, pd.DataFrame(summaries, columns=columns)


def build_plot(daily, metrics, *, config=DEFAULT_CONFIG):
    """图表横坐标使用 CSV 的实际日编号。"""
    import matplotlib.pyplot as plt

    labels = {
        "history": f"{config.window_size}-day history",
        "classification_default": "Classifier p > 0.50",
        "classification_cost": f"Classifier p > {config.cost_threshold}",
        "mse": "MSE regression",
        "pinball": f"Pinball q={config.quantile}",
    }
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8), layout="constrained")
    costs = metrics["cost"].to_numpy(dtype=float)
    peak_cost = float(costs.max())
    rescale = peak_cost > 1e12 or 0 < peak_cost < 0.01
    plotted_costs = costs / peak_cost if rescale else costs
    bars = ax[0].barh(metrics["strategy"].map(labels), plotted_costs)
    ax[0].invert_yaxis()
    ax[0].set_title(f"Misclassification cost on {len(daily)} test days")
    ax[0].set_xlabel("Fraction of maximum cost" if rescale else "Example cost units")
    ax[0].set_xlim(0, max(float(plotted_costs.max()) * 1.22, 1))
    cost_labels = [f"{value:,.0f}" if not rescale and value.is_integer() else f"{value:.4g}" for value in costs]
    ax[0].bar_label(bars, cost_labels, padding=4)

    ax[1].plot(daily["instant"], daily["count"], label="Observed rentals", alpha=0.7)
    ax[1].plot(daily["instant"], daily["mse_demand"], label="MSE forecast", alpha=0.85)
    ax[1].plot(daily["instant"], daily["pinball_demand"], label=f"Quantile {config.quantile}", alpha=0.75)
    ax[1].axhline(
        config.demand_threshold, color="0.35", linestyle="--",
        label=f"Demand threshold ({config.demand_threshold:g})",
    )
    ax[1].set_title("Walk-forward rental forecasts")
    ax[1].set_xlabel("Day (instant)")
    ax[1].set_ylabel("Rentals")
    ax[1].legend()
    return fig


def export_results(daily, metrics, figure, output_dir):
    """在同一文件系统提交完整结果目录，独立运行各自保留一份输出。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=output_dir) as temporary:
        staged = Path(temporary)
        daily.to_csv(staged / "predictions.csv", index=False)
        metrics.to_csv(staged / "metrics.csv", index=False)
        figure.savefig(staged / "experiments.png", dpi=150)
        result = output_dir / f"run-{staged.name.removeprefix('.staging-')}"
        staged.rename(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="按时间回测 Pedal Bikeshare 拖车决策")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="按日统计的 CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="保存独立运行结果的根目录")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="训练设备，默认使用单线程 CPU")
    parser.add_argument("--no-show", action="store_true", help="保存图片，不打开图窗")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 环境无法使用 CUDA")
    if args.device == "cpu":
        torch.set_num_threads(1)
    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")

    try:
        daily, metrics = run_experiments(args.data, device=args.device)
        fig = build_plot(daily, metrics)
        result = export_results(daily, metrics, fig, args.output_dir)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    print(f"前向评估共 {len(daily)} 个测试日，日编号 {daily.instant.iloc[0]}–{daily.instant.iloc[-1]}")
    print(metrics.to_string(index=False, na_rep="—", float_format=lambda value: f"{value:.4f}"))
    print(f"结果路径 {result.resolve()}")
    if not args.no_show:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
