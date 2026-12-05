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
from simulate_trading import TradingSimulator  # noqa: E402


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
        entry_threshold=0.5, long_short=False, top_n=None
    )

    daily = result["daily"]
    # First day has no position (signal shifted); four +10% days remain.
    assert daily["n_positions"].iloc[0] == 0
    assert np.isclose(result["metrics"]["total_return"], 1.10 ** 4 - 1, rtol=1e-6)
