"""双分支 CNN 通道注意力与时间注意力的配对消融实验。"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

import train_bikeshare_cnn as core


ARCHITECTURES = ("plain_cnn", "channel_only", "temporal_only", "attention_cnn")
DEFAULT_SEEDS = (42, 7, 123)
STRICT = "strict_calendar_only"
OBSERVED = "with_observed_weather"

ARCHITECTURE_LABELS = {
    "plain_cnn": "Mean pooling",
    "channel_only": "ECA only",
    "temporal_only": "Temporal only",
    "attention_cnn": "ECA + temporal",
}
MODE_LABELS = {
    "classification": "Classification",
    "regression_mse": "MSE",
    "regression_pinball": "Pinball",
}


class ECA1D(nn.Module):
    """在卷积通道间共享门控，初始增益为 1。"""

    def __init__(self, kernel_size=3):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("通道注意力核宽须为正奇数")
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, features):
        summary = features.mean(dim=-1).unsqueeze(1)
        gain = self.conv(summary).sigmoid().transpose(1, 2)
        return features * (0.5 + gain)


class CalendarGuidedTemporalAttentionPool(nn.Module):
    """用当日日历编码对历史卷积位置打分，加上每个滞后位置的偏置。"""

    def __init__(self, seq_channels, today_dim, window_size, attn_dim=8):
        super().__init__()
        self.key = nn.Linear(seq_channels, attn_dim, bias=False)
        self.query = nn.Linear(today_dim, attn_dim)
        self.lag_bias = nn.Parameter(torch.zeros(window_size))
        self.scale = 1 / math.sqrt(attn_dim)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)

    def forward(self, seq_feats, today_feat):
        # 初始查询为零，有相同的均匀池化起点。学习后，日历能改变各位置的相对得分。
        if seq_feats.shape[-1] != len(self.lag_bias):
            raise ValueError("历史长度与注意力窗口不一致")
        positions = seq_feats.transpose(1, 2)
        key = self.key(positions)
        query = self.query(today_feat.detach()).unsqueeze(-1)
        scores = torch.bmm(key, query).squeeze(-1) * self.scale + self.lag_bias
        weights = scores.softmax(dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), positions).squeeze(1)
        return pooled, weights


class AttentionDualBranchCNN(core.DualBranchBikeshareCNN):
    def __init__(self, seq_channels, today_dim, window_size=7, *, architecture="attention_cnn"):
        if architecture not in ARCHITECTURES:
            raise ValueError(f"未知注意力架构 {architecture!r}")
        # 四组先以完全相同的顺序初始化共享层。
        super().__init__(seq_channels, today_dim)
        self.cnn_branch = self.cnn_branch[:-2]
        self.average = nn.AdaptiveAvgPool1d(1)
        # 独立保存随机状态，让仅时间和组合组的时间层也从同一组权重开始。
        with torch.random.fork_rng(devices=[]):
            self.temporal_attn_pool = (
                CalendarGuidedTemporalAttentionPool(32, 24, window_size)
                if architecture in {"temporal_only", "attention_cnn"} else None
            )
        with torch.random.fork_rng(devices=[]):
            self.channel_attn = ECA1D() if architecture in {"channel_only", "attention_cnn"} else nn.Identity()

    def forward(self, x_seq, x_today, return_attn=False):
        history = self.channel_attn(self.cnn_branch(x_seq))
        today = self.today_branch(x_today)
        if self.temporal_attn_pool is None:
            context = self.average(history).squeeze(-1)
            length = history.shape[-1]
            weights = history.new_full((history.shape[0], length), 1 / length) if return_attn else None
        else:
            context, weights = self.temporal_attn_pool(history, today)
        forecast = self.head(torch.cat((context, today), dim=1)).squeeze(-1)
        return (forecast, weights) if return_attn else forecast


def _paired_model(seq_channels, today_dim, window_size, architecture, seed, fold):
    # SeedSequence 为每个种子和测试段生成独立的初始化、Dropout 与采样随机流。
    init_seed, fit_seed, batch_seed = np.random.SeedSequence((seed, fold)).generate_state(3).tolist()
    core.set_seed(init_seed)
    model = AttentionDualBranchCNN(seq_channels, today_dim, window_size, architecture=architecture)
    core.set_seed(fit_seed)
    return model, torch.Generator().manual_seed(batch_seed)


def _attention_statistics(weights):
    if weights.ndim != 2 or not weights.shape[1] or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("时间注意力权重须为有限、非负的矩阵")
    weights = weights.astype(np.float64)
    totals = weights.sum(axis=1, keepdims=True)
    if not np.allclose(totals, 1, rtol=1e-5, atol=1e-6):
        raise ValueError("每个测试日的时间注意力权重之和须为 1")
    weights /= totals
    entropy = -(weights * np.log(np.maximum(weights, np.finfo(float).tiny))).sum(axis=1)
    length = weights.shape[1]
    return {
        "max_temporal_weight": weights.max(axis=1),
        "normalized_entropy": np.clip(entropy / math.log(length), 0, 1) if length > 1 else np.ones(len(weights)),
        "effective_positions": np.clip(np.exp(entropy), 1, length),
    }


def _logistic_baseline(history, today, labels, folds):
    features = np.column_stack((history.mean(axis=1, dtype=np.float64), history[:, -1, :], today))
    scores, constant_folds = [], 0
    for training, testing in folds:
        targets = labels[training]
        if (targets == targets[0]).all():
            scores.append(np.full(len(testing), targets[0], dtype=float))
            constant_folds += 1
            continue
        scaler = StandardScaler()
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(scaler.fit_transform(features[training]), targets)
        scores.append(model.predict_proba(scaler.transform(features[testing]))[:, 1])
    return np.concatenate(scores), constant_folds


def _run_condition(
    df, today_columns, history_columns, config, device, *,
    feature_setting, architectures, modes, seeds,
):
    history, today, counts, labels, instants = core.build_samples(
        df, today_columns, history_columns, config.window_size, config.demand_threshold
    )
    first_sample = config.initial_train_days - config.window_size
    folds = core.make_forward_folds(len(instants), first_sample, config.n_folds)
    actual = labels[first_sample:].astype(bool)
    true_count = counts[first_sample:]
    dates = pd.DataFrame({
        "instant": instants[first_sample:],
        "test_segment": np.repeat(np.arange(1, len(folds) + 1), [len(te) for _, te in folds]),
        "workingday": df["workingday"].to_numpy()[config.initial_train_days:],
        "feature_setting": feature_setting,
        "true_count": true_count,
        "true_high": actual.astype(int),
    })

    # 特征与切分相同的各组共享标准化结果，各标准化器只拟合该段之前的数据。
    prepared_folds = [
        core.standardize_fold(history[tr], today[tr], history[te], today[te])
        for tr, te in folds
    ]
    records, summaries = [], []

    def record(
        architecture, mode, seed, scores, *, hire=None, parameters=np.nan, weights=None, constant_folds=np.nan,
    ):
        is_probability = mode in {"baseline", "classification"}
        threshold = config.cost_threshold if is_probability else config.demand_threshold
        if hire is None:
            hire = scores > threshold
        daily_cost, decision = core._score_decision(actual, hire, config)
        keys = {"architecture": architecture, "mode": mode, "seed": seed}
        daily = dates.assign(**keys, pred_score=scores, hire_decision=hire.astype(int), assumed_cost=daily_cost)
        summary = {
            "feature_setting": feature_setting, **keys, **decision,
            "parameters": parameters, "constant_folds": constant_folds,
        }
        if is_probability:
            summary.update(core._probability_metrics(actual, scores))
        elif mode == "regression_pinball":
            summary.update(core._pinball_metrics(true_count, scores, config))
        else:
            summary.update(core._regression_metrics(true_count, scores))
        if weights is not None:
            stats = _attention_statistics(weights)
            daily = daily.assign(**stats)
            for i, lag in enumerate(range(weights.shape[1], 0, -1)):
                daily[f"attn_t_minus_{lag}"] = weights[:, i]
            summary.update({name: values.mean() for name, values in stats.items()})
        records.append(daily)
        summaries.append(summary)

    if feature_setting == STRICT:
        record("always_hire", "baseline", -1, np.ones(len(actual)))
        past_high = df["count"].gt(config.demand_threshold).shift().rolling(config.window_size).sum()
        high_days = past_high.to_numpy()[config.initial_train_days:]
        record("recent_rule", "baseline", -1, high_days / config.window_size, hire=high_days >= 2)
        logistic, fallback = _logistic_baseline(history, today, labels, folds)
        record("logistic", "baseline", -1, logistic, constant_folds=fallback)

    for mode in modes:
        target = labels if mode == "classification" else counts / core.DEMAND_SCALE
        for seed in seeds:
            for architecture in architectures:
                scores, temporal_weights = [], []
                for fold, ((tr, _), prepared) in enumerate(zip(folds, prepared_folds), start=1):
                    seq_train, today_train, seq_test, today_test = prepared
                    model, generator = _paired_model(
                        history.shape[-1], today.shape[-1], config.window_size, architecture, seed, fold
                    )
                    prediction, weights = core._fit_and_predict(
                        seq_train, today_train, target[tr], seq_test, today_test, mode, config, device,
                        model=model, batch_generator=generator, capture_attention=True,
                    )
                    scores.append(prediction)
                    temporal_weights.append(weights)
                parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
                record(
                    architecture, mode, seed, np.concatenate(scores).astype(float),
                    parameters=parameters, weights=np.concatenate(temporal_weights),
                )
    return pd.concat(records, ignore_index=True), pd.DataFrame(summaries)


def run_attention_experiments(
    data_path=core.DATA_PATH, *, config=core.DEFAULT_CONFIG, seeds=DEFAULT_SEEDS,
    modes=core.MODES, include_observed_weather=False, device="cpu",
):
    """按相同日期、特征和随机流训练四组模型，并输出逐日与分种子指标。"""
    seeds = tuple(replace(config, seed=seed).seed for seed in seeds)
    modes = tuple(modes)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("随机种子须非空且不重复")
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(core.MODES):
        raise ValueError("须指定至少一个不同的合法训练任务")
    if include_observed_weather and "classification" not in modes:
        modes = (*modes, "classification")
    df, calendar, history = core.load_and_engineer_features(data_path)
    daily, metrics = _run_condition(
        df, calendar, history, config, device,
        feature_setting=STRICT, architectures=ARCHITECTURES, modes=modes, seeds=seeds,
    )
    if include_observed_weather:
        observed_daily, observed_metrics = _run_condition(
            df, [*calendar, *core.WEATHER_COLUMNS], history, config, device, feature_setting=OBSERVED,
            architectures=("plain_cnn", "attention_cnn"), modes=("classification",), seeds=seeds[:1],
        )
        daily = pd.concat([daily, observed_daily], ignore_index=True)
        metrics = pd.concat([metrics, observed_metrics], ignore_index=True)

    key = ["feature_setting", "mode", "seed"]
    plain_costs = metrics.loc[metrics["architecture"].eq("plain_cnn"), [*key, "cost"]].rename(
        columns={"cost": "plain_cost"}
    )
    metrics = metrics.merge(plain_costs, how="left", on=key, validate="many_to_one")
    metrics["cost_delta_to_plain"] = metrics["cost"] - metrics.pop("plain_cost")
    return daily, metrics


def build_ablation_plot(daily, metrics, config):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    strict = metrics[metrics["feature_setting"].eq(STRICT)]
    models = strict[strict["architecture"].isin(ARCHITECTURES)]
    modes = models["mode"].unique()
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 4.5), layout="constrained")
    colors = dict(zip(ARCHITECTURES, ("#65758b", "#c17b31", "#268075", "#8256a5")))

    cost_axis, weights_axis, forecast_axis = axes
    positions = np.arange(len(modes))
    width = 0.18
    max_cost = float(strict["cost"].max())
    scale = max_cost if max_cost > 1e12 or 0 < max_cost < 0.01 else 1.0
    for i, architecture in enumerate(ARCHITECTURES):
        arm = models[models["architecture"].eq(architecture)].assign(cost=lambda table: table["cost"] / scale)
        group = arm.groupby("mode")["cost"]
        cost_axis.bar(
            positions + (i - 1.5) * width, group.mean().reindex(modes), width,
            yerr=group.std(ddof=0).reindex(modes), color=colors[architecture],
            label=ARCHITECTURE_LABELS[architecture], capsize=2,
        )
    baseline_cost = strict.loc[strict["architecture"].eq("recent_rule"), "cost"].iloc[0]
    cost_axis.axhline(baseline_cost / scale, ls="--", color="0.3", label=f"{config.window_size}-day rule")
    logistic_cost = strict.loc[strict["architecture"].eq("logistic"), "cost"].iloc[0]
    cost_axis.axhline(logistic_cost / scale, ls=":", color="0.25", label="Logistic regression")
    cost_axis.set_xticks(positions, [MODE_LABELS[mode] for mode in modes])
    cost_axis.set_title("Paired decision cost")
    cost_axis.set_ylabel("Cost" if scale == 1 else "Fraction of maximum cost")
    cost_axis.legend(fontsize=8)

    view_mode = "classification" if "classification" in modes else modes[0]
    samples = daily[daily["feature_setting"].eq(STRICT) & daily["mode"].eq(view_mode)]
    lag_columns = [f"attn_t_minus_{lag}" for lag in range(config.window_size, 0, -1)]
    positions = np.arange(len(lag_columns))
    learned = ("temporal_only", "attention_cnn")
    for n, architecture in enumerate(learned):
        weights = samples.loc[samples["architecture"].eq(architecture), lag_columns]
        boxes = weights_axis.boxplot(
            [weights[column] * 100 for column in lag_columns],
            positions=positions + (2 * n - 1) * 0.16, widths=0.28,
            manage_ticks=False, showfliers=False, patch_artist=True,
        )
        for box in boxes["boxes"]:
            box.set_facecolor(colors[architecture])
    weights_axis.axhline(100 / len(lag_columns), ls=":", color="0.35")
    weights_axis.set_xticks(positions, [f"t−{lag}" for lag in range(config.window_size, 0, -1)])
    weights_axis.set_title(f"Weight by convolution position · {MODE_LABELS[view_mode]}")
    weights_axis.set_ylabel("Daily pooling weight (%)")
    weights_axis.legend(handles=[
        Patch(facecolor=colors[architecture], label=ARCHITECTURE_LABELS[architecture])
        for architecture in learned
    ], fontsize=8)

    seed = samples["seed"].iloc[0]
    plain = samples[samples["architecture"].eq("plain_cnn") & samples["seed"].eq(seed)]
    forecast_axis.plot(
        plain["instant"], plain["true_high" if view_mode == "classification" else "true_count"],
        label="Observed", color="0.45", alpha=0.65,
    )
    for architecture in ("plain_cnn", "temporal_only"):
        arm = samples[samples["architecture"].eq(architecture) & samples["seed"].eq(seed)]
        forecast_axis.plot(
            arm["instant"], arm["pred_score"], color=colors[architecture], label=ARCHITECTURE_LABELS[architecture],
        )
    forecast_axis.axhline(
        config.cost_threshold if view_mode == "classification" else config.demand_threshold,
        color="0.35", ls="--", label="Decision threshold",
    )
    forecast_axis.set_title(f"Walk-forward {MODE_LABELS[view_mode]} · seed {seed}")
    forecast_axis.set_xlabel("Day (instant)")
    forecast_axis.set_ylabel("Probability" if view_mode == "classification" else "Rentals")
    forecast_axis.legend(fontsize=8)
    return figure


def main(argv=None):
    parser = argparse.ArgumentParser(description="比较通道与时间注意力在共享单车前向回测中的作用")
    parser.add_argument("--data", default=core.DATA_PATH, type=Path, help="每日数据 CSV")
    parser.add_argument("--output-dir", default=Path("outputs"), type=Path, help="运行结果根目录")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", default=core.DEFAULT_CONFIG.epochs, type=int, help="每段固定训练轮数")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, nargs="+", type=int, help="配对实验的随机种子")
    parser.add_argument("--modes", default=core.MODES, nargs="+", choices=core.MODES, help="运行的训练任务")
    parser.add_argument("--observed-weather", action="store_true", help="用首个种子加跑分类模型的当天实测天气对照")
    parser.add_argument("--no-show", action="store_true", help="保存图片，不打开图窗")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 环境无法使用 CUDA")
    if args.device == "cpu":
        torch.set_num_threads(1)
    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    try:
        config = replace(core.DEFAULT_CONFIG, epochs=args.epochs)
        daily, metrics = run_attention_experiments(
            args.data, config=config, seeds=args.seeds, modes=args.modes,
            include_observed_weather=args.observed_weather, device=args.device,
        )
        figure = build_ablation_plot(daily, metrics, config)
        output = core.export_results(daily, metrics, figure, args.output_dir)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    names = ["feature_setting", "architecture", "mode", "seed", "cost", "cost_delta_to_plain",
             "parameters", "max_temporal_weight", "effective_positions"]
    print(metrics[names].to_string(index=False, na_rep="—", float_format=lambda value: f"{value:.4g}"))
    print(f"逐日结果与图表已保存到 {output.resolve()}")
    if not args.no_show:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
