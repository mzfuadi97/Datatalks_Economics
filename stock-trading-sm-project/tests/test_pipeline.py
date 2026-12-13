"""Fast, network-free smoke tests for the core pipeline components."""
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from data_collector import DataCollector  # noqa: E402
from data_processor import DataProcessor  # noqa: E402
from generate_latest_signals import build_latest_signals  # noqa: E402
from simulate_trading import TradingSimulator  # noqa: E402
from train_ml_models import MLModelTrainer  # noqa: E402


def _two_symbol_frame(n=12):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rows = []
    for sym, base in [("AAA", 100.0), ("BBB", 50.0)]:
        for i, d in enumerate(dates):
            rows.append({"symbol": sym, "date": d, "Close": base * (1.01 ** i)})
    return pd.DataFrame(rows)


def test_target_uses_future_returns():
    processor = DataProcessor()
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    # +10% over the next 5 days at the start; then a crash.
    close = [100, 102, 104, 106, 108, 110, 90, 80, 70, 60]
    df = pd.DataFrame({"symbol": "AAA", "date": dates, "Close": close})

    out = processor.prepare_target_variable(df, target_horizon=5, upsample_threshold=0.02)

    assert out.loc[0, "target"] == 1
    assert out.loc[4, "target"] == -1
    assert out.loc[4, "future_returns"] < -0.02
    # The last `horizon` rows have no future price and must not be labelled as Up.
    assert (out["target"].tail(5) != 1).all()
    # Unobservable horizon rows are unlabelled (NaN), never fabricated Hold.
    assert out["target"].tail(5).isna().all()
    assert out["future_returns"].tail(5).isna().all()
    assert out["target"].head(5).notna().all()


def test_lag_features_do_not_cross_symbols():
    processor = DataProcessor()
    df = _two_symbol_frame()
    out = processor.create_lag_features(df, ["Close"], max_lag=2)

    for sym in ["AAA", "BBB"]:
        g = out[out["symbol"] == sym].sort_values("date")
        assert g["Close_lag_1"].iloc[0] is np.nan or pd.isna(g["Close_lag_1"].iloc[0])
        assert pd.isna(g["Close_lag_2"].iloc[0])
        # Second row lag 1 must equal that symbol's own first close.
        assert np.isclose(g["Close_lag_1"].iloc[1], g["Close"].iloc[0])


def test_rolling_features_are_causal():
    processor = DataProcessor()
    df = _two_symbol_frame()
    base = processor.create_rolling_features(df, ["Close"], windows=[3])

    changed = df.copy()
    # Corrupt the future: a causal rolling feature must not change in the past.
    changed.loc[changed.index[-1], "Close"] = 1e9

    altered = processor.create_rolling_features(changed, ["Close"], windows=[3])
    rolling_cols = [c for c in base.columns if c not in df.columns]
    pd.testing.assert_frame_equal(
        base[rolling_cols].iloc[:-1], altered[rolling_cols].iloc[:-1]
    )


def test_collector_accepts_datetime_objects():
    collector = DataCollector(
        symbols=["AAA"],
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 2, 1),
    )
    assert collector.start_date == pd.Timestamp("2023-01-01")
    assert collector.end_date == pd.Timestamp("2023-02-01")


def test_simulator_shifts_positions_by_one_day():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    rows = []
    for sym in ["AAA", "BBB"]:
        for i, d in enumerate(dates):
            rows.append({
                "symbol": sym,
                "date": d,
                "Close": 100.0 * (1.10 ** i),
                "prob_up": 1.0,
                "prob_down": 0.0,
                "target": 1,
                "BENCHMARK_returns": 0.0,
            })
    preds = pd.DataFrame(rows)

    sim = TradingSimulator(preds, initial_capital=100_000)
    result = sim.simulate_vectorized_strategy(
        entry_threshold=0.5, long_short=False, top_n=None, commission=0.0
    )

    daily = result["daily"]
    # First day has no position (signal shifted); four +10% days remain.
    assert daily["n_positions"].iloc[0] == 0
    assert np.isclose(result["metrics"]["total_return"], 1.10 ** 4 - 1, rtol=1e-6)


def _rising_signal_frame():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    rows = []
    for sym in ["AAA", "BBB"]:
        for i, d in enumerate(dates):
            rows.append({
                "symbol": sym, "date": d, "Close": 100.0 * (1.10 ** i),
                "prob_up": 1.0, "prob_down": 0.0, "target": 1,
                "BENCHMARK_returns": 0.0,
            })
    return pd.DataFrame(rows)


def test_vectorized_commission_reduces_return():
    preds = _rising_signal_frame()
    sim = TradingSimulator(preds, initial_capital=100_000)

    free = sim.simulate_vectorized_strategy(
        entry_threshold=0.5, long_short=False, top_n=None, commission=0.0)
    charged = sim.simulate_vectorized_strategy(
        entry_threshold=0.5, long_short=False, top_n=None, commission=0.001)

    assert charged["metrics"]["total_return"] < free["metrics"]["total_return"]
    assert charged["daily"]["transaction_cost"].sum() > 0
    # Entry turnover happens exactly once (first executed day).
    assert np.isclose(charged["daily"]["turnover"].iloc[1], 1.0)


def test_iterative_executes_previous_day_signal():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    rows = []
    prices = {"AAA": [100.0, 120.0, 132.0, 145.2], "BBB": [50.0] * 4}
    for sym in ["AAA", "BBB"]:
        for i, d in enumerate(dates):
            prob_up = 1.0 if (sym == "AAA" and i in (0, 1)) else 0.0
            rows.append({
                "symbol": sym, "date": d, "Close": prices[sym][i],
                "prob_up": prob_up, "prob_down": 0.0, "target": 0,
                "BENCHMARK_returns": 0.0,
            })
    sim = TradingSimulator(pd.DataFrame(rows), initial_capital=100_000)
    result = sim.simulate_iterative_strategy(
        entry_threshold=0.5, top_n=1, commission=0.0)

    daily = result["daily"]
    # No trade on the signal day itself; execution happens next day.
    assert daily["n_positions"].iloc[0] == 0
    assert daily["n_positions"].iloc[1] == 1
    assert pd.Timestamp(daily["signal_date"].iloc[1]) == dates[0]
    # Bought at day-1 close (120), then +10% and +10% remain.
    assert np.isclose(result["metrics"]["total_return"], 1.10 ** 2 - 1, rtol=1e-6)


def test_dl_sequences_never_cross_symbols():
    X = pd.DataFrame({"f": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    y = pd.Series([0, 0, 1, 1, 2, 2])
    symbols = pd.Series(["AAA", "AAA", "AAA", "BBB", "BBB", "BBB"])

    seqs, targets, positions = MLModelTrainer._create_sequences_by_symbol(
        X.values, y.to_numpy(), symbols.to_numpy(), seq_len=2)

    assert positions.tolist() == [2, 5]
    assert targets.tolist() == [1, 2]
    assert seqs[0].tolist() == [[0.0], [1.0]]
    assert seqs[1].tolist() == [[3.0], [4.0]]


def test_prepare_data_excludes_forbidden_and_unlabelled():
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rows = []
    for sym in ["AAA", "BBB"]:
        for i, d in enumerate(dates):
            rows.append({
                "symbol": sym, "date": d, "Close": 100.0 + i,
                "feature_a": float(i), "BENCHMARK_returns": 0.01,
                "target": np.nan if i >= 15 else (1 if i % 3 == 0 else 0),
                "future_returns": np.nan if i >= 15 else 0.03,
                "continuous_target": 0.03,
            })
    trainer = MLModelTrainer(seed=42)
    X_train, X_test, y_train, y_test, encoders = trainer.prepare_data(
        pd.DataFrame(rows), target_col="target")

    for forbidden in ["target", "future_returns", "continuous_target",
                      "BENCHMARK_returns", "symbol", "date"]:
        assert forbidden not in X_train.columns
    assert "symbol_encoded" in X_train.columns
    assert "symbol" in encoders
    # 20 rows/symbol minus 5 unlabelled per symbol = 30 labelled rows.
    assert len(X_train) + len(X_test) == 30
    assert y_train.notna().all() and y_test.notna().all()


def test_latest_signals_ranks_and_filters():
    rows = [
        {"symbol": "AAA", "date": pd.Timestamp("2024-01-02"), "Close": 100.0,
         "prob_up": 0.90, "prob_down": 0.05, "pred_class": 1, "target": np.nan,
         "RSI": 50.0, "MACD": 1.0, "VOLUME_RATIO": 2.0},
        {"symbol": "BBB", "date": pd.Timestamp("2024-01-02"), "Close": 50.0,
         "prob_up": 0.80, "prob_down": 0.05, "pred_class": 1, "target": np.nan,
         "RSI": 90.0, "MACD": 1.0, "VOLUME_RATIO": 2.0},
        {"symbol": "CCC", "date": pd.Timestamp("2024-01-02"), "Close": 25.0,
         "prob_up": 0.10, "prob_down": 0.85, "pred_class": -1, "target": np.nan,
         "RSI": 30.0, "MACD": -1.0, "VOLUME_RATIO": 0.5},
        {"symbol": "AAA", "date": pd.Timestamp("2024-01-01"), "Close": 99.0,
         "prob_up": 0.10, "prob_down": 0.10, "pred_class": 0, "target": 0.0,
         "RSI": 50.0, "MACD": 1.0, "VOLUME_RATIO": 2.0},
    ]
    out = build_latest_signals(pd.DataFrame(rows))

    assert set(pd.to_datetime(out["signal_date"]).dt.date) == {pd.Timestamp("2024-01-02").date()}
    by_symbol = out.set_index("symbol")
    assert by_symbol.loc["AAA", "recommended_position"] == "LONG"
    # BBB fails the RSI<70 sim4 filter despite high prob_up.
    assert by_symbol.loc["BBB", "recommended_position"] == "NONE"
    assert by_symbol.loc["CCC", "recommended_position"] == "SHORT"
    assert out.iloc[0]["symbol"] == "AAA"


def test_train_all_uses_shared_validation_for_selection():
    rng = np.random.default_rng(42)
    n = 300
    X = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
    })
    # Learnable pattern so the tree fits something real.
    y = pd.Series(np.where(X["f1"] + X["f2"] > 0.5, 1, 0))
    X_test = X.iloc[:50].copy()
    y_test = y.iloc[:50].copy()

    trainer = MLModelTrainer(seed=42)
    trainer.train_all_models(
        X, X_test, y, y_test,
        models_to_train=["decision_tree"], cv_splits=2,
    )

    # Selection score exists, is a valid F1, and best-model selection works
    # without touching the test set.
    assert "decision_tree" in trainer.selection_scores
    assert 0.0 <= trainer.selection_scores["decision_tree"] <= 1.0
    assert trainer.select_best_model(return_name=True) == "decision_tree"


def test_evaluate_model_per_class_with_float_labels():
    trainer = MLModelTrainer(seed=42)
    y_true = pd.Series([-1.0, 0.0, 1.0, 1.0])
    y_pred = pd.Series([-1.0, 0.0, 1.0, 0.0])
    metrics = trainer._evaluate_model(y_true, y_pred)

    assert metrics["recall_up"] == 0.5
    assert metrics["precision_up"] == 1.0
    assert metrics["recall_down"] == 1.0
