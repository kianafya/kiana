"""Focused regression checks for the paired attention ablation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import train_bikeshare_cnn as core
import 注意力集中改进 as attention


ARCHITECTURES = ("plain_cnn", "channel_only", "temporal_only", "attention_cnn")
BASELINES = ("always_hire", "recent_rule", "logistic")


class AttentionRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous_threads)

    def test_shared_initialization_and_uniform_pooling(self):
        x_seq = torch.linspace(-1, 1, 4 * 3 * 7).reshape(4, 3, 7)
        x_today = torch.linspace(-1, 1, 4 * 6).reshape(4, 6)
        torch.manual_seed(137)
        baseline = core.DualBranchBikeshareCNN(3, 6).eval()
        with torch.no_grad():
            baseline_scores = baseline(x_seq, x_today)
        baseline_state = baseline.state_dict()

        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                torch.manual_seed(137)
                model = attention.AttentionDualBranchCNN(
                    3, 6, window_size=7, architecture=architecture
                ).eval()
                self.assertIsInstance(model, core.DualBranchBikeshareCNN)
                state = model.state_dict()
                self.assertTrue(baseline_state.keys() <= state.keys())
                for name, value in baseline_state.items():
                    torch.testing.assert_close(state[name], value, rtol=0, atol=0, msg=name)
                with torch.no_grad():
                    scores, weights = model(x_seq, x_today, return_attn=True)
                self.assertEqual(tuple(scores.shape), (4,))
                self.assertEqual(tuple(weights.shape), (4, 7))
                torch.testing.assert_close(weights, torch.full_like(weights, 1 / 7))
                torch.testing.assert_close(scores, baseline_scores, rtol=1e-6, atol=1e-6)

    def test_calendar_can_reverse_temporal_ranking_and_context_is_convex(self):
        pool = attention.CalendarGuidedTemporalAttentionPool(
            seq_channels=1, today_dim=1, window_size=3, attn_dim=8
        )
        with torch.no_grad():
            pool.key.weight.zero_()
            pool.key.weight[0, 0] = 1
            if pool.key.bias is not None:
                pool.key.bias.zero_()
            pool.query.weight.zero_()
            pool.query.weight[0, 0] = 1
            if pool.query.bias is not None:
                pool.query.bias.zero_()
            pool.lag_bias.zero_()
        history = torch.tensor([[[-1.0, 0.5, 2.0]], [[-1.0, 0.5, 2.0]]])
        calendar = torch.tensor([[1.0], [-1.0]])
        context, weights = pool(history, calendar)

        self.assertEqual(tuple(weights.shape), (2, 3))
        self.assertTrue(torch.all(weights > 0))
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
        self.assertEqual(weights[0].argmax().item(), 2)
        self.assertEqual(weights[1].argmax().item(), 0)
        expected = torch.sum(history * weights.unsqueeze(1), dim=-1)
        torch.testing.assert_close(context, expected)
        self.assertTrue(torch.all(context >= history.min(dim=-1).values))
        self.assertTrue(torch.all(context <= history.max(dim=-1).values))

    def test_paired_arms_share_sampling_and_initial_dropout_streams(self):
        x_seq = torch.linspace(-1, 1, 4 * 3 * 7).reshape(4, 3, 7)
        x_today = torch.linspace(-1, 1, 4 * 6).reshape(4, 6)
        reference = None
        channel_weights = None
        temporal_weights = None
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model, generator = attention._paired_model(3, 6, 7, architecture, 42, 1)
                self.assertIsInstance(model, attention.AttentionDualBranchCNN)
                self.assertIsInstance(generator, torch.Generator)
                sampler_draws = torch.rand(20, generator=generator)
                dropout_sample = F.dropout(torch.ones(128), p=0.25, training=True)
                model.train()
                with torch.no_grad():
                    initial_scores = model(x_seq, x_today)
                if reference is None:
                    reference = sampler_draws, dropout_sample, initial_scores
                else:
                    torch.testing.assert_close(sampler_draws, reference[0], rtol=0, atol=0)
                    torch.testing.assert_close(dropout_sample, reference[1], rtol=0, atol=0)
                    torch.testing.assert_close(initial_scores, reference[2], rtol=1e-5, atol=1e-6)
                if architecture == "channel_only":
                    channel_weights = model.channel_attn.conv.weight.detach().clone()
                if architecture == "temporal_only":
                    temporal_weights = model.temporal_attn_pool.key.weight.detach().clone()
                if architecture == "attention_cnn":
                    torch.testing.assert_close(model.channel_attn.conv.weight, channel_weights, rtol=0, atol=0)
                    torch.testing.assert_close(
                        model.temporal_attn_pool.key.weight, temporal_weights, rtol=0, atol=0
                    )

    def test_logistic_history_mean_handles_large_finite_values(self):
        history = np.full((4, 7, 1), 1e38, dtype=np.float32)
        history[1] *= 0.5
        today = np.zeros((4, 1), dtype=np.float32)
        labels = np.array([0, 1, 0, 1])
        folds = [(np.array([0, 1]), np.array([2, 3]))]
        with np.errstate(over="raise"):
            scores, constant_folds = attention._logistic_baseline(history, today, labels, folds)
        self.assertEqual(constant_folds, 0)
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((0 <= scores) & (scores <= 1)).all())

    def test_rolling_experiment_preserves_dates_costs_and_attention_summaries(self):
        # Real observations retain their features and targets; only the arbitrary
        # day identifiers are moved so that instant cannot be used as a row index.
        # The first training segment has one demand class, while later dates
        # contain both classes. This also exercises the logistic fallback.
        raw = pd.read_csv(core.DATA_PATH).iloc[56:84].copy().reset_index(drop=True)
        raw["instant"] += 1000
        config = core.ExperimentConfig(
            window_size=7, initial_train_days=14, n_folds=2, batch_size=4, epochs=1,
            false_positive_cost=2000, false_negative_cost=500,
        )
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "shifted.csv"
            raw.iloc[::-1].to_csv(csv_path, index=False)
            daily, metrics = attention.run_attention_experiments(
                data_path=csv_path, config=config, seeds=(42,),
                modes=("classification",), include_observed_weather=True, device="cpu",
            )

        weight_cols = [f"attn_t_minus_{lag}" for lag in range(7, 0, -1)]
        self.assertTrue({
            "feature_setting", "architecture", "mode", "seed", "instant",
            "test_segment", "workingday", "true_count", "true_high", "pred_score",
            "hire_decision", "assumed_cost", "max_temporal_weight",
            "normalized_entropy", "effective_positions", *weight_cols,
        }.issubset(daily.columns))
        self.assertTrue({
            "feature_setting", "architecture", "mode", "seed", "cost",
            "cost_delta_to_plain", "parameters",
        }.issubset(metrics.columns))
        settings = ("strict_calendar_only", "with_observed_weather")
        self.assertEqual(set(daily.feature_setting), set(settings))
        self.assertEqual(set(metrics.feature_setting), set(settings))
        expected_days = raw.iloc[config.initial_train_days:]
        self.assertFalse((raw.iloc[:config.initial_train_days]["count"] > config.demand_threshold).any())
        self.assertEqual(set(expected_days["count"] > config.demand_threshold), {False, True})
        for setting in settings:
            with self.subTest(setting=setting):
                selected = daily[daily.feature_setting == setting]
                selected_metrics = metrics[metrics.feature_setting == setting]
                arms = (BASELINES + ARCHITECTURES if setting == "strict_calendar_only"
                        else ("plain_cnn", "attention_cnn"))
                expected_architectures = set(arms)
                self.assertEqual(set(selected.architecture), expected_architectures)
                self.assertEqual(set(selected_metrics.architecture), expected_architectures)
                self.assertEqual(len(selected_metrics), len(expected_architectures))
                if setting == "strict_calendar_only":
                    params = selected_metrics.set_index("architecture")["parameters"]
                    self.assertGreater(params["channel_only"], params["plain_cnn"])
                    self.assertGreater(params["temporal_only"], params["plain_cnn"])
                    self.assertEqual(
                        params["attention_cnn"] + params["plain_cnn"],
                        params["channel_only"] + params["temporal_only"],
                    )
                plain_cost = selected_metrics.loc[
                    selected_metrics.architecture == "plain_cnn", "cost"
                ].iloc[0]
                for architecture in arms:
                    with self.subTest(architecture=architecture):
                        rows = selected[selected.architecture == architecture].sort_values("instant")
                        metric = selected_metrics[selected_metrics.architecture == architecture].iloc[0]
                        self.assertEqual(len(rows), len(expected_days))
                        self.assertEqual(set(rows["mode"]), {
                            "baseline" if architecture in BASELINES else "classification"
                        })
                        self.assertEqual(set(rows["seed"]), {-1 if architecture in BASELINES else 42})
                        self.assertEqual(metric["mode"], "baseline" if architecture in BASELINES else "classification")
                        self.assertEqual(metric["seed"], -1 if architecture in BASELINES else 42)
                        np.testing.assert_array_equal(rows.instant, expected_days.instant)
                        np.testing.assert_array_equal(rows.workingday, expected_days.workingday)
                        np.testing.assert_array_equal(rows.true_count, expected_days["count"])
                        np.testing.assert_array_equal(
                            rows.true_high, expected_days["count"] > config.demand_threshold
                        )
                        self.assertEqual(rows.test_segment.nunique(), config.n_folds)
                        self.assertEqual(rows.test_segment.iloc[:7].nunique(), 1)
                        self.assertEqual(rows.test_segment.iloc[7:].nunique(), 1)
                        self.assertTrue(np.isfinite(rows.pred_score).all())
                        self.assertTrue(rows.hire_decision.isin([0, 1]).all())
                        if architecture == "recent_rule":
                            past_high = raw["count"].gt(config.demand_threshold).shift().rolling(7).sum()
                            expected_high_days = past_high.iloc[config.initial_train_days:].to_numpy()
                            np.testing.assert_allclose(rows.pred_score, expected_high_days / 7)
                            np.testing.assert_array_equal(rows.hire_decision, expected_high_days >= 2)
                        actual = rows.true_high.to_numpy(dtype=bool)
                        hire = rows.hire_decision.to_numpy(dtype=bool)
                        costs = np.where(
                            actual & ~hire, config.false_negative_cost,
                            np.where(~actual & hire, config.false_positive_cost, 0),
                        )
                        np.testing.assert_allclose(rows.assumed_cost, costs)
                        self.assertAlmostEqual(metric["cost"], float(costs.sum()))
                        if architecture in ARCHITECTURES:
                            self.assertGreater(metric["parameters"], 0)
                            self.assertAlmostEqual(metric["cost_delta_to_plain"], metric["cost"] - plain_cost)
                            weights = rows[weight_cols].to_numpy(dtype=float)
                            self.assertTrue(np.isfinite(weights).all())
                            self.assertTrue((weights > 0).all())
                            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
                            entropy = -(weights * np.log(weights)).sum(axis=1)
                            np.testing.assert_allclose(rows.max_temporal_weight, weights.max(axis=1), atol=1e-6)
                            np.testing.assert_allclose(rows.normalized_entropy, entropy / np.log(7), atol=1e-6)
                            np.testing.assert_allclose(rows.effective_positions, np.exp(entropy), atol=1e-6)
                            if architecture in ("plain_cnn", "channel_only"):
                                np.testing.assert_allclose(weights, 1 / 7, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
