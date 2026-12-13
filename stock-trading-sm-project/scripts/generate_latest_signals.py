"""Emit next-day trading signals from the most recent prediction date.

The signal shown for date ``t`` is the decision formed after the close on
``t``; per the simulation rules it is executable only at the close on the
next trading day. This script never places orders -- it only ranks the
latest model output and applies the same entry filters used by sim4/sim2.
"""
from pathlib import Path

import pandas as pd

ENTRY_THRESHOLD = 0.42
TOP_N = 5
RSI_MAX_ENTRY = 70.0
VOLUME_RATIO_MIN = 1.0

OPTIONAL_FEATURES = [
    "pred_class",
    "target",
    "RSI",
    "MACD",
    "VOLUME_RATIO",
    "ATR",
    "ROLLING_VOL_20",
    "BB_width",
    "MACRO_VIX",
    "MACRO_VIX_CHANGE",
    "MACRO_YIELD_CURVE_SLOPE",
    "BENCHMARK_returns",
]


def _filter_pass(series: pd.Series, condition: pd.Series) -> pd.Series:
    """Pass a filter only when the feature exists and satisfies it."""
    return series.notna() & condition.fillna(False)


def build_latest_signals(preds: pd.DataFrame) -> pd.DataFrame:
    """Return one ranked row per symbol for the latest prediction date."""
    required = {"symbol", "date", "Close", "prob_up", "prob_down"}
    missing = required.difference(preds.columns)
    if missing:
        raise ValueError(f"predictions missing required columns: {sorted(missing)}")
    if preds.empty:
        raise ValueError("predictions are empty")

    df = preds.copy()
    df["date"] = pd.to_datetime(df["date"])
    signal_date = df["date"].max()
    latest = df[df["date"] == signal_date].copy()

    reasons = []
    sim4_pass = latest["prob_up"] > ENTRY_THRESHOLD
    reasons.append(pd.Series("prob_up>0.42", index=latest.index))

    if "RSI" in latest.columns:
        ok = _filter_pass(latest["RSI"], latest["RSI"] < RSI_MAX_ENTRY)
        sim4_pass &= ok
        reasons.append(pd.Series("RSI<70", index=latest.index))
    if "VOLUME_RATIO" in latest.columns:
        ok = _filter_pass(latest["VOLUME_RATIO"], latest["VOLUME_RATIO"] > VOLUME_RATIO_MIN)
        sim4_pass &= ok
        reasons.append(pd.Series("VOLUME_RATIO>1.0", index=latest.index))
    if "MACD" in latest.columns:
        ok = _filter_pass(latest["MACD"], latest["MACD"] > 0)
        sim4_pass &= ok
        reasons.append(pd.Series("MACD>0", index=latest.index))

    latest["signal_date"] = signal_date
    latest["rank_prob_up"] = latest["prob_up"].rank(ascending=False, method="min").astype(int)
    latest["rank_prob_down"] = latest["prob_down"].rank(ascending=False, method="min").astype(int)
    latest["sim4_candidate"] = sim4_pass.fillna(False)

    long_symbols = (
        latest.loc[latest["sim4_candidate"]]
        .sort_values("prob_up", ascending=False)
        .head(TOP_N)["symbol"]
        .tolist()
    )
    short_symbols = (
        latest.loc[latest["prob_down"] > ENTRY_THRESHOLD]
        .sort_values("prob_down", ascending=False)
        .head(TOP_N)["symbol"]
        .tolist()
    )

    def _position(symbol: str) -> str:
        in_long = symbol in long_symbols
        in_short = symbol in short_symbols
        if in_long and in_short:
            return "CONFLICT"
        if in_long:
            return "LONG"
        if in_short:
            return "SHORT"
        return "NONE"

    latest["recommended_position"] = latest["symbol"].map(_position)
    latest["filter_note"] = " AND ".join(r.iloc[0] for r in reasons if len(r))

    keep = ["signal_date", "symbol", "date", "Close", "prob_up", "prob_down",
            "rank_prob_up", "rank_prob_down", "sim4_candidate",
            "recommended_position", "filter_note"]
    keep += [c for c in OPTIONAL_FEATURES if c in latest.columns and c not in keep]
    out = latest[keep].sort_values("prob_up", ascending=False).reset_index(drop=True)
    return out


def write_latest_signals(preds: pd.DataFrame, csv_path, md_path=None) -> pd.DataFrame:
    """Build latest signals and write CSV (and optional Markdown summary)."""
    signals = build_latest_signals(preds)

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    signals.to_csv(csv_path, index=False)

    if md_path is not None:
        md_path = Path(md_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        signal_date = signals["signal_date"].iloc[0]
        longs = signals[signals["recommended_position"] == "LONG"]
        shorts = signals[signals["recommended_position"] == "SHORT"]
        conflicts = signals[signals["recommended_position"] == "CONFLICT"]

        def _fmt(frame: pd.DataFrame) -> str:
            if frame.empty:
                return "- none"
            prob_col = "prob_up" if "prob_up" in frame.columns else frame.columns[0]
            return "\n".join(
                f"- {row.symbol}: {prob_col}={float(getattr(row, prob_col)):.4f}, Close={float(row.Close):.2f}"
                for row in frame.itertuples()
            )

        lines = [
            "# Latest Signals",
            "",
            f"- Signal date (decision after close): {pd.Timestamp(signal_date).date()}",
            "- Execution: next trading day close only (no same-day execution)",
            f"- Entry threshold: prob > {ENTRY_THRESHOLD}; sim4 filters: {signals['filter_note'].iloc[0]}",
            f"- Universe scanned: {len(signals)} symbols",
            "",
            "## Long candidates (top sim4 filter pass, executed next day)",
            _fmt(longs),
            "",
            "## Short candidates (top prob_down, executed next day)",
            _fmt(shorts),
            "",
            "## Conflicts (both long and short screens selected)",
            _fmt(conflicts),
            "",
            "This file is a research signal summary, not an order. "
            "Full ranked table: `latest_signals.csv`.",
        ]
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return signals


if __name__ == "__main__":
    from config import BASE_DIR, PROCESSED_DIR

    preds_path = PROCESSED_DIR / "predictions.parquet"
    if not preds_path.exists():
        raise SystemExit(f"Predictions not found: {preds_path}. Run train_ml_models.py first.")

    preds = pd.read_parquet(preds_path)
    results_dir = BASE_DIR / "results"
    signals = write_latest_signals(
        preds,
        results_dir / "latest_signals.csv",
        results_dir / "latest_signals.md",
    )
    signal_date = signals["signal_date"].iloc[0]
    print(f"Latest signal date: {pd.Timestamp(signal_date).date()}")
    print(signals[signals["recommended_position"].isin(["LONG", "SHORT", "CONFLICT"])].to_string(index=False))
    print(f"Saved {results_dir / 'latest_signals.csv'} and {results_dir / 'latest_signals.md'}")
