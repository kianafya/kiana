"""Regression checks for the forward-looking Bikeshare evaluation."""

import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

import train_bikeshare_cnn as bikeshare


DATA_PATH = Path(__file__).resolve().parents[1] / "pedal_bikeshare_data.csv"
STRATEGIES = (
    "history",
    "classification_default",
    "classification_cost",
    "mse",
    "pinball",
)


class BikeshareRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.csv_path = Path(self.temp_dir.name) / "days.csv"
        self.raw = pd.read_csv(DATA_PATH).iloc[:30].copy().reset_index(drop=True)
        # Nonzero-based IDs make positional-index mistakes visible.
        self.raw["instant"] = np.arange(101, 131)
        self.raw.loc[0, "weathersit"] = 4
        self.raw["count"] = 5000
        self.raw.loc[[5, 11, 15, 22, 27], "count"] = 7000
        self.raw.loc[20, "count"] = 6000  # Threshold equality is not high demand.
        self.config = bikeshare.ExperimentConfig(
            window_size=5,
            initial_train_days=12,
            n_folds=3,
            batch_size=4,
            epochs=1,
        )
        self.write_fixture(self.raw)

    def write_fixture(self, df):
        # A harmless extra column and reverse order exercise the CSV contract.
        df.assign(extra="ignored").iloc[::-1].to_csv(self.csv_path, index=False)

    @staticmethod
    def constant_predictions(X_seq_tr, X_today_tr, y_tr, X_seq_test,
                             X_today_test, mode, config, device):
        values = {
            "classification": 0.4,
            "regression_mse": 6200.0,
            "regression_pinball": 5900.0,
        }
        return np.full(len(X_seq_test), values[mode], dtype=float)

    def test_config_rejects_invalid_or_nonfinite_values(self):
        cases = (
            {"batch_size": 1},
            {"window_size": 7, "initial_train_days": 8},
            {"n_folds": 0},
            {"epochs": 0},
            {"false_positive_cost": -1},
            {"false_negative_cost": float("nan")},
            {"learning_rate": float("inf")},
            {"demand_threshold": float("nan")},
            {"false_negative_cost": 10**400},
            {"false_positive_cost": 1.0, "false_negative_cost": 1e20},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bikeshare.ExperimentConfig(**kwargs)

    def test_config_normalizes_numpy_scalars(self):
        config = bikeshare.ExperimentConfig(
            seed=np.int64(17), batch_size=np.int64(4),
            false_positive_cost=np.int64(2**62), false_negative_cost=np.int64(2**62),
        )
        self.assertIs(type(config.seed), int)
        self.assertIs(type(config.batch_size), int)
        self.assertIs(type(config.false_positive_cost), float)
        self.assertEqual(config.cost_threshold, 0.5)
        self.assertEqual(config.quantile, 0.5)

    def test_export_keeps_runs_separate_and_cleans_failed_output(self):
        output_dir = self.csv_path.parent / "outputs"
        figure = Mock()
        figure.savefig.side_effect = lambda path, **_: path.write_bytes(b"plot")
        metrics = pd.DataFrame({"cost": [2000]})
        first = bikeshare.export_results(pd.DataFrame({"instant": [1]}), metrics, figure, output_dir)

        figure.savefig.side_effect = OSError("unable to save plot")
        with self.assertRaisesRegex(OSError, "unable to save plot"):
            bikeshare.export_results(pd.DataFrame({"instant": [2]}), metrics, figure, output_dir)
        self.assertEqual(list(output_dir.iterdir()), [first])

        figure.savefig.side_effect = lambda path, **_: path.write_bytes(b"plot")
        second = bikeshare.export_results(pd.DataFrame({"instant": [2]}), metrics, figure, output_dir)
        self.assertNotEqual(first, second)
        self.assertEqual(pd.read_csv(first / "predictions.csv")["instant"].tolist(), [1])
        self.assertEqual(pd.read_csv(second / "predictions.csv")["instant"].tolist(), [2])
        self.assertEqual({p.name for p in second.iterdir()}, {"predictions.csv", "metrics.csv", "experiments.png"})

    def test_loader_rejects_rows_with_more_fields_than_header(self):
        header, *rows = self.csv_path.read_text().splitlines()
        shifted = "\n".join([header, *(f"{row},extra" for row in rows)])
        self.csv_path.write_text(shifted)
        with self.assertRaisesRegex(ValueError, "字段数"):
            bikeshare.load_and_engineer_features(self.csv_path)

    def test_loader_rejects_ambiguous_records_and_corrupted_counts(self):
        header, first, *rest = self.raw.assign(note=1).to_csv(index=False).splitlines()
        fields = first.split(",")
        del fields[header.split(",").index("count")]
        cases = (
            ("missing field with optional tail", "\n".join([header, ",".join(fields), *rest]), "字段数"),
            ("duplicate header", "\n".join([f"{header},count", *(f"{row},999" for row in [first, *rest])]), "重复"),
            ("boolean counts", self.raw.assign(count=False).to_csv(index=False), "count"),
            ("NUL in count", self.raw.assign(count="6500\x00junk").to_csv(index=False), "count"),
        )
        for name, content, error in cases:
            with self.subTest(name=name):
                self.csv_path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    bikeshare.load_and_engineer_features(self.csv_path)

    def test_loader_preserves_valid_quoted_compressed_records(self):
        path = self.csv_path.with_suffix(".csv.gz")
        notes = ['contains, "quotes"\nand a newline', "", "x" * 131_073] + ["optional"] * (len(self.raw) - 3)
        data = self.raw.copy()
        data.insert(0, "campaign,weather", notes)
        data.iloc[::-1].to_csv(
            path, index=False, encoding="utf-8-sig", lineterminator="\r\n",
        )
        field_limit = csv.field_size_limit()
        loaded, _, _ = bikeshare.load_and_engineer_features(path)
        self.assertEqual(csv.field_size_limit(), field_limit)
        self.assertEqual(loaded["campaign,weather"].tolist(), notes)
        np.testing.assert_array_equal(loaded["count"], self.raw["count"])

    def test_real_training_rejects_nonfinite_mse_loss(self):
        self.write_fixture(self.raw.head(4).assign(count=1e23))
        config = replace(self.config, window_size=1, initial_train_days=3, n_folds=1, batch_size=2)
        with self.assertRaisesRegex(ValueError, "训练损失"):
            bikeshare.run_cv_experiment("regression_mse", data_path=self.csv_path, config=config)

    def test_classifier_rejects_nonfinite_logit_before_sigmoid(self):
        self.write_fixture(self.raw.head(4))
        config = replace(self.config, window_size=1, initial_train_days=3, n_folds=1, batch_size=2)

        class NonfiniteAtInference(bikeshare.DualBranchBikeshareCNN):
            def forward(self, x_seq, x_today):
                prediction = super().forward(x_seq, x_today)
                return prediction if self.training else torch.full_like(prediction, float("inf"))

        with patch.object(bikeshare, "DualBranchBikeshareCNN", NonfiniteAtInference):
            with self.assertRaisesRegex(ValueError, "非有限的预测值"):
                bikeshare.run_cv_experiment(data_path=self.csv_path, config=config)

    def test_aggregate_cost_overflow_is_reported(self):
        config = replace(self.config, false_positive_cost=4e307, false_negative_cost=4e307)
        with self.assertRaisesRegex(ValueError, "总成本"):
            bikeshare._score_decision(np.ones(5, dtype=bool), np.zeros(5, dtype=bool), config)

    def test_plot_handles_large_finite_costs_and_precise_thresholds(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        config = replace(self.config, false_positive_cost=1, false_negative_cost=999)
        daily = pd.DataFrame({"instant": [113], "count": [6000], "mse_demand": [6000], "pinball_demand": [6001]})
        metrics = pd.DataFrame({"strategy": ["classification_cost", "pinball"], "cost": [1.6e308, 0]})
        figure = bikeshare.build_plot(daily, metrics, config=config)
        self.addCleanup(plt.close, figure)
        figure.canvas.draw()
        self.assertTrue(np.isfinite(figure.axes[0].get_xlim()).all())
        self.assertEqual(
            [label.get_text() for label in figure.axes[0].get_yticklabels()],
            ["Classifier p > 0.001", "Pinball q=0.999"],
        )

    def test_pinball_preserves_overprediction_cost_weight(self):
        config = replace(self.config, false_positive_cost=1, false_negative_cost=6e15)
        loss = bikeshare.PinballLoss(config.quantile, overprediction_weight=config.cost_threshold)
        predicted = torch.tensor([6e15], dtype=torch.float64)
        self.assertAlmostEqual(loss(predicted, torch.zeros_like(predicted)).item(), 1.0)

        self.write_fixture(self.raw.assign(count=0))

        def forecasts(X_seq_tr, X_today_tr, y_tr, X_seq_test, X_today_test, mode, config, device):
            return np.full(len(X_seq_test), 0.5 if mode == "classification" else 6e15)

        with patch.object(bikeshare, "_predict_fold", side_effect=forecasts):
            _, metrics = bikeshare.run_experiments(self.csv_path, config=config)
        self.assertAlmostEqual(metrics.set_index("strategy").loc["pinball", "pinball_loss"], 1.0)

    def test_score_and_decision_agree_at_float32_boundary(self):
        config = replace(self.config, false_positive_cost=0.123456789, false_negative_cost=0.876543211)

        def scores(X_seq_tr, X_today_tr, y_tr, X_seq_test, X_today_test, mode, config, device):
            value = 0.12345679 if mode == "classification" else 5900
            return np.full(len(X_seq_test), value, dtype=np.float32)

        with patch.object(bikeshare, "_predict_fold", side_effect=scores):
            daily, _ = bikeshare.run_experiments(self.csv_path, config=config)
        self.assertTrue(daily["prob_high_demand"].gt(config.cost_threshold).all())
        self.assertTrue(daily["hire_classification_cost"].eq(1).all())

    def test_loader_sorts_and_exposes_only_known_today_features(self):
        df, today_cols, seq_cols = bikeshare.load_and_engineer_features(self.csv_path)
        self.assertEqual(
            today_cols,
            ["holiday", "workingday", "mnth_sin", "mnth_cos",
             "weekday_sin", "weekday_cos"],
        )
        np.testing.assert_array_equal(df["instant"], self.raw["instant"])
        for col in ("count", "temp", "hum", "windspeed", "weather_1",
                    "weather_2", "weather_3", "weather_4"):
            with self.subTest(column=col):
                self.assertIn(col, seq_cols)
                self.assertNotIn(col, today_cols)
        np.testing.assert_array_equal(
            df.loc[0, ["weather_1", "weather_2", "weather_3", "weather_4"]]
              .to_numpy(dtype=int),
            [0, 0, 0, 1],
        )

    def test_loader_rejects_invalid_columns_values_and_instants(self):
        cases = {}
        cases["missing column"] = self.raw.drop(columns="count")
        for label, column, value in (
            ("missing value", "count", np.nan),
            ("nonfinite value", "temp", np.inf),
            ("month out of range", "mnth", 13),
            ("weekday out of range", "weekday", 7),
            ("bad holiday", "holiday", 2),
            ("bad working day", "workingday", -1),
            ("bad weather", "weathersit", 5),
        ):
            df = self.raw.copy()
            df.loc[0, column] = value
            cases[label] = df
        df = self.raw.copy()
        df["instant"] = df["instant"].astype(float)
        df.loc[0, "instant"] = 101.5
        cases["noninteger instant"] = df
        df = self.raw.copy()
        df.loc[1, "instant"] = df.loc[0, "instant"]
        cases["duplicate instant"] = df
        df = self.raw.copy()
        df.loc[1, "instant"] = 999
        cases["nonconsecutive instant"] = df
        for label, df in cases.items():
            with self.subTest(case=label):
                self.write_fixture(df)
                with self.assertRaises(ValueError):
                    bikeshare.load_and_engineer_features(self.csv_path)

    def test_samples_use_previous_rows_and_actual_instant_ids(self):
        df, today_cols, seq_cols = bikeshare.load_and_engineer_features(self.csv_path)
        X_seq, X_today, y_reg, y_cls, instants = bikeshare.build_samples(
            df, today_cols, seq_cols, window_size=5, demand_threshold=6000
        )
        self.assertEqual(X_seq.shape, (25, 5, len(seq_cols)))
        self.assertEqual(X_today.shape, (25, len(today_cols)))
        np.testing.assert_allclose(X_seq[0], df.loc[:4, seq_cols].to_numpy(dtype=float))
        np.testing.assert_allclose(X_today[0], df.loc[5, today_cols].to_numpy(dtype=float))
        np.testing.assert_array_equal(y_reg, self.raw["count"].to_numpy()[5:])
        np.testing.assert_array_equal(y_cls, (self.raw["count"].to_numpy()[5:] > 6000))
        np.testing.assert_array_equal(instants, self.raw["instant"].to_numpy()[5:])

        changed = df.copy()
        changed.loc[5, ["temp", "hum", "windspeed", "count"]] = [0.9, 0.9, 0.9, 9000]
        changed_X_seq, changed_X_today, *_ = bikeshare.build_samples(
            changed, today_cols, seq_cols, window_size=5, demand_threshold=6000
        )
        np.testing.assert_array_equal(changed_X_seq[0], X_seq[0])
        np.testing.assert_array_equal(changed_X_today[0], X_today[0])
        with self.assertRaises(ValueError):
            bikeshare.build_samples(df.iloc[:5], today_cols, seq_cols, window_size=5)

    def test_forward_folds_cover_each_test_day_once_without_future_training(self):
        folds = bikeshare.make_forward_folds(359, initial_train_size=105, n_folds=5)
        self.assertEqual([len(test) for _, test in folds], [51, 51, 51, 51, 50])
        np.testing.assert_array_equal(np.concatenate([test for _, test in folds]),
                                      np.arange(105, 359))
        for train, test in folds:
            self.assertTrue(np.issubdtype(train.dtype, np.integer))
            self.assertTrue(np.issubdtype(test.dtype, np.integer))
            np.testing.assert_array_equal(train, np.arange(test[0]))
            np.testing.assert_array_equal(test, np.arange(test[0], test[-1] + 1))
            self.assertLess(train[-1], test[0])
        for args in ((5, 1, 2), (5, 5, 1), (5, 3, 3), (5, 3, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bikeshare.make_forward_folds(*args)
        with np.errstate(over="raise"), self.assertRaisesRegex(ValueError, "数据不足"):
            bikeshare.make_forward_folds(np.uint64(3), np.uint64(4), 1)

    def test_standardization_fits_training_features_only(self):
        seq_train = np.array([[[1.0], [2.0]], [[3.0], [4.0]]])
        today_train = np.array([[1.0], [3.0]])
        seq_test = np.array([[[1000.0], [1001.0]]])
        today_test = np.array([[1000.0]])
        scaled_train, scaled_today, scaled_test, scaled_today_test = (
            bikeshare.standardize_fold(seq_train, today_train, seq_test, today_test)
        )
        np.testing.assert_allclose(scaled_train, (seq_train - 2.5) / np.sqrt(1.25))
        np.testing.assert_allclose(scaled_test, (seq_test - 2.5) / np.sqrt(1.25))
        np.testing.assert_allclose(scaled_today, (today_train - 2.0))
        np.testing.assert_allclose(scaled_today_test, (today_test - 2.0))

    def test_experiment_fits_only_prior_targets_and_reconciles_costs(self):
        calls = []

        def spy(X_seq_tr, X_today_tr, y_tr, X_seq_test, X_today_test,
                mode, config, device):
            self.assertEqual(len(X_seq_tr), len(X_today_tr))
            self.assertEqual(len(X_seq_tr), len(y_tr))
            self.assertEqual(len(X_seq_test), len(X_today_test))
            calls.append((mode, len(y_tr), len(X_seq_test), np.array(y_tr)))
            return self.constant_predictions(X_seq_tr, X_today_tr, y_tr,
                                             X_seq_test, X_today_test, mode,
                                             config, device)

        with patch.object(bikeshare, "_predict_fold", side_effect=spy):
            daily, metrics = bikeshare.run_experiments(
                data_path=self.csv_path, config=self.config, device="cpu"
            )

        modes = ("classification", "regression_mse", "regression_pinball")
        self.assertEqual(len(calls), 9)
        self.assertCountEqual([(mode, train, test) for mode, train, test, _ in calls],
                              [(mode, train, 6) for mode in modes for train in (7, 13, 19)])
        all_counts = self.raw["count"].to_numpy()
        for mode, train, _, targets in calls:
            expected = all_counts[5:5 + train]
            if mode == "classification":
                np.testing.assert_array_equal(targets, expected > 6000)
            else:
                # Regression may use original counts or the existing 1,000-count
                # scaling internally; either must preserve the exact past prefix.
                self.assertTrue(
                    np.array_equal(targets, expected)
                    or np.array_equal(targets, expected / 1000),
                    f"{mode} targets do not match the training prefix",
                )

        expected_columns = {"instant", "fold", "count", "high_demand",
                            "prob_high_demand", "history_high_demand_rate",
                            "mse_demand", "pinball_demand"}
        expected_columns.update(f"{kind}_{strategy}" for strategy in STRATEGIES
                                for kind in ("hire", "cost"))
        self.assertTrue(expected_columns.issubset(daily.columns))
        self.assertTrue({"strategy", "n_days", "tp", "fp", "fn", "tn",
                         "accuracy", "recall", "cost", "roc_auc", "brier_score",
                         "rmse", "mae", "pinball_loss", "quantile_coverage"}
                        .issubset(metrics.columns))
        np.testing.assert_array_equal(daily["instant"], self.raw["instant"].to_numpy()[12:])
        np.testing.assert_array_equal(daily["fold"], np.repeat([1, 2, 3], 6))
        np.testing.assert_array_equal(daily["count"], all_counts[12:])
        actual = all_counts[12:] > 6000
        np.testing.assert_array_equal(daily["high_demand"], actual)
        history_rates = np.array([(all_counts[i - 5:i] > 6000).mean()
                                  for i in range(12, len(all_counts))])
        np.testing.assert_allclose(daily["history_high_demand_rate"], history_rates)
        decisions = {
            "history": history_rates > 0.2,
            "classification_default": np.zeros(len(actual), dtype=bool),
            "classification_cost": np.ones(len(actual), dtype=bool),
            "mse": np.ones(len(actual), dtype=bool),
            "pinball": np.zeros(len(actual), dtype=bool),
        }
        np.testing.assert_allclose(daily["prob_high_demand"], 0.4)
        np.testing.assert_allclose(daily["mse_demand"], 6200)
        np.testing.assert_allclose(daily["pinball_demand"], 5900)
        self.assertEqual(set(metrics["strategy"]), set(STRATEGIES))
        self.assertEqual(len(metrics), len(STRATEGIES))
        by_strategy = metrics.set_index("strategy")
        for strategy, hire in decisions.items():
            with self.subTest(strategy=strategy):
                costs = np.where(hire & ~actual, 500,
                                 np.where(~hire & actual, 2000, 0))
                np.testing.assert_array_equal(daily[f"hire_{strategy}"], hire)
                np.testing.assert_array_equal(daily[f"cost_{strategy}"], costs)
                row = by_strategy.loc[strategy]
                self.assertEqual(row["n_days"], len(actual))
                self.assertEqual(row["tp"], np.sum(hire & actual))
                self.assertEqual(row["fp"], np.sum(hire & ~actual))
                self.assertEqual(row["fn"], np.sum(~hire & actual))
                self.assertEqual(row["tn"], np.sum(~hire & ~actual))
                self.assertEqual(row["cost"], np.sum(costs))
        self.assertAlmostEqual(
            by_strategy.loc["classification_default", "brier_score"],
            np.mean((actual - 0.4) ** 2),
        )
        self.assertAlmostEqual(by_strategy.loc["history", "brier_score"],
                               np.mean((actual - history_rates) ** 2))
        mse_error = all_counts[12:] - 6200
        self.assertAlmostEqual(by_strategy.loc["mse", "rmse"],
                               np.sqrt(np.mean(mse_error ** 2)))
        self.assertAlmostEqual(by_strategy.loc["mse", "mae"], np.mean(np.abs(mse_error)))
        quantile_error = all_counts[12:] - 5900
        self.assertAlmostEqual(by_strategy.loc["pinball", "pinball_loss"],
                               np.maximum(0.8 * quantile_error, -0.2 * quantile_error).mean())
        self.assertAlmostEqual(by_strategy.loc["pinball", "quantile_coverage"],
                               np.mean(all_counts[12:] <= 5900))

    def test_nondefault_costs_control_decisions_and_pinball_loss(self):
        config = bikeshare.ExperimentConfig(
            window_size=5, initial_train_days=12, n_folds=3,
            batch_size=4, epochs=1,
            false_positive_cost=2000, false_negative_cost=500,
        )
        with patch.object(bikeshare, "_predict_fold", side_effect=self.constant_predictions):
            daily, metrics = bikeshare.run_experiments(
                data_path=self.csv_path, config=config, device="cpu"
            )
        actual = self.raw["count"].to_numpy()[12:] > 6000
        np.testing.assert_array_equal(daily["hire_classification_cost"], np.zeros(len(actual)))
        np.testing.assert_array_equal(daily["cost_classification_cost"],
                                      np.where(actual, 500, 0))
        np.testing.assert_array_equal(daily["cost_mse"], np.where(actual, 0, 2000))
        quantile_error = self.raw["count"].to_numpy()[12:] - 5900
        self.assertAlmostEqual(
            metrics.set_index("strategy").loc["pinball", "pinball_loss"],
            np.maximum(0.2 * quantile_error, -0.8 * quantile_error).mean(),
        )

    def test_history_rate_preserves_threshold_comparison_precision(self):
        self.raw["count"] = self.raw["count"].astype(float)
        self.raw.loc[10, "count"] = 7000
        self.raw.loc[11, "count"] = 6000.0001
        self.write_fixture(self.raw)
        with patch.object(bikeshare, "_predict_fold", side_effect=self.constant_predictions):
            daily, _ = bikeshare.run_experiments(
                data_path=self.csv_path, config=self.config, device="cpu"
            )
        first_day = daily.iloc[0]
        self.assertAlmostEqual(first_day["history_high_demand_rate"], 0.4)
        self.assertEqual(first_day["hire_history"], 1)

    def test_single_class_metrics_are_well_defined_or_nan(self):
        self.raw["count"] = 5000
        self.write_fixture(self.raw)
        with patch.object(bikeshare, "_predict_fold", side_effect=self.constant_predictions):
            daily, metrics = bikeshare.run_experiments(
                data_path=self.csv_path, config=self.config, device="cpu"
            )
        self.assertFalse(daily["high_demand"].any())
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                row = metrics.set_index("strategy").loc[strategy]
                self.assertTrue(np.isnan(row["recall"]))
                self.assertEqual(row["tp"], 0)
                self.assertEqual(row["fn"], 0)
                self.assertEqual(row["fp"] + row["tn"], len(daily))
        for strategy in ("history", "classification_default", "classification_cost"):
            self.assertTrue(np.isnan(metrics.set_index("strategy").loc[strategy, "roc_auc"]))

    def test_legacy_wrapper_preserves_order_and_rejects_unknown_mode_first(self):
        with patch.object(bikeshare, "load_and_engineer_features") as load:
            with self.assertRaises(ValueError):
                bikeshare.run_cv_experiment("regression_typo", data_path="missing.csv",
                                           config=self.config, device="cpu")
            load.assert_not_called()
        expected_counts = self.raw["count"].to_numpy()[12:]
        modes = {"classification": 0.4, "regression_mse": 6200,
                 "regression_pinball": 5900}
        with patch.object(bikeshare, "_predict_fold", side_effect=self.constant_predictions):
            for mode, prediction in modes.items():
                with self.subTest(mode=mode):
                    preds, classes, counts = bikeshare.run_cv_experiment(
                        mode, data_path=self.csv_path, config=self.config, device="cpu"
                    )
                    np.testing.assert_allclose(preds, prediction)
                    np.testing.assert_array_equal(classes, expected_counts > 6000)
                    np.testing.assert_array_equal(counts, expected_counts)


if __name__ == "__main__":
    unittest.main()
