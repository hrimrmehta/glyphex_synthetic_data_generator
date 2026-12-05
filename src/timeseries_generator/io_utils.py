"""
Turns one or more generated signals into a timestamped pandas DataFrame and
writes it to CSV.
"""
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.timeseries_generator.pattern_builder import PatternVariant
from src.timeseries_generator.signal_generator import GroundTruthEvent

SET = "synthetic/benchmark/basic_patterns"
OUTPUT_DIR = Path("data") / SET
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_timestamps(length: int, start_time: str = "2026-01-01T00:00:00Z", sample_period_seconds: float = 1) -> pd.Series:
    """
    Build a UTC DatetimeIndex of 'length' evenly spaced timestamps
    """
    start = pd.to_datetime(start_time, utc=True)
    return start + pd.to_timedelta(np.arange(length) * sample_period_seconds, unit="s")


def build_signal_dataframe(signals: dict[str, np.ndarray], start_time: str = "2026-01-01T00:00:00Z", sample_period_seconds: float = 1) -> pd.DataFrame:
    """
    Combine a {column_name: 1D array} dict into one DataFrame indexed by timestamp.
    All signals must have the same length.
    """
    lengths = { name: len(signal) for name, signal in signals.items() }

    if len(set(lengths.values())) != 1:
        raise ValueError(f"All signals must have the same length. Got: {lengths}")

    n_samples = next(iter(lengths.values()))
    first_signal = next(iter(signals.values()))
    timestamps = create_timestamps(len(first_signal), start_time, sample_period_seconds)
    df = pd.DataFrame(signals, index=timestamps)
    return df


def save_signal_dataframe(df, output_path, sep=";"):
    """Write a signal DataFrame to CSV with a ISO-8601 'timestamp' column (millisecond precision, 'Z' suffix)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    out_df = df.copy()
    ts = pd.to_datetime(out_df.index, utc=True).strftime("%Y-%m-%dT%H:%M:%S.%f").str.slice(0, 23) + "Z"

    out_df.insert(0, "timestamp", ts)
    out_df = out_df.reset_index(drop=True)

    out_df.to_csv(output_path, index=False, sep=sep)

    print(f"Saved {len(out_df)} rows -> {output_path}")


def safe(x):
    """
    Sanitize a value for use inside a variable/label name (e.g. '0.5' -> '0p5')
    """
    return (str(x).replace(".", "p").replace("-", "m").
            replace("/", "_").replace("\\", "_").replace(" ", "_"))



def generate_timestamps(n_samples: int, sampling_rate: float = 1, start_time: str = "2026-01-01T00:00:00Z") -> pd.Series:
    """
    Generate one timestamp per signal sample.
    sampling_rate = no of samples per second
    """

    start = pd.Timestamp(start_time)

    timestamps = start + pd.to_timedelta( np.arange(n_samples) / sampling_rate, unit="s",)

    timestamps = (
            timestamps
            .strftime("%Y-%m-%dT%H:%M:%S.%f")
            .str.slice(0, 23)
            + "Z"
    )

    return pd.Series(timestamps)


def build_synthetic_dataframe(signals: dict[str, np.ndarray], sampling_rate: float = 1, start_time: str = "2026-01-01T00:00:00Z") -> pd.DataFrame:
    """
    Convert one or more synthetic 1D signals into a dataframe.
    input:
        signals = {
            "signal_1": np.ndarray(...),
            "signal_2": np.ndarray(...),
        }
    """
    lengths = { name: len(signal) for name, signal in signals.items() }

    if len(set(lengths.values())) != 1:
        raise ValueError(f"All signals must have the same length. Got: {lengths}")

    n_samples = next(iter(lengths.values()))

    df = pd.DataFrame(signals)
    df.insert(0, "timestamp", generate_timestamps(n_samples=n_samples, sampling_rate=sampling_rate, start_time=start_time,),)

    return df


def generate_columns(df: pd.DataFrame, file_name: str, folder_name: str) -> dict:
    """
    Generate the column -> series ID mapping
    """

    columns = {}

    for col in df.columns:
        if col == "timestamp":
            continue
        columns[col] = f"{safe(col)}_{safe(file_name)}_{safe(folder_name)}"

    return columns


def save_series_ids(columns: dict, file_name: str,):
    series_ids = list(columns.values())

    out_path = OUTPUT_DIR / f"{file_name}.series.json"

    with open(out_path, "w") as f:
        json.dump({"seriesIds": series_ids}, f, indent=2,)

    print(f"Saved Series IDs: {out_path}")


# ground truth serialization
def variant_to_dict( variant: PatternVariant, ) -> dict:
    """
    Convert PatternVariant into JSON-safe dictionary.
    """
    data = asdict(variant)
    # Explicitly convert numpy integer values, if any, inside lengths_override
    if data["lengths_override"] is not None:
        data["lengths_override"] = [ int(x) for x in data["lengths_override"] ]
    return data


def save_ground_truth(ground_truth: dict[str, list[GroundTruthEvent]], file_name: str, signal_length: int, sampling_rate: float, baseline_value: float, noise_sigma: float | None, baseline_drift: float | None, start_time: str):
    """
    Save signal generation metadata and pattern ground truth.
    """
    out_path = ( OUTPUT_DIR / f"{file_name}.ground_truth.json" )
    metadata = {
        # @todo: allow different noise and drift per time series / signal?
        "signals": {
            "length": int(signal_length),
            "sampling_rate": float(sampling_rate),
            "sampling_interval_seconds": float( 1.0 / sampling_rate ),
            "start_time": start_time,
            "baseline_value": baseline_value,
            "noise_sigma": noise_sigma,
            "baseline_drift": baseline_drift,
        },
        "ground_truth": {
            signal_name: {
                "events": [
                    {
                        "pattern_name": event.pattern_name,
                        "start": int(event.start),
                        "end": int(event.end),
                        "length": int(event.length),
                        "start_time": (pd.Timestamp(start_time) + pd.to_timedelta(event.start / sampling_rate, unit="s")).strftime( "%Y-%m-%dT%H:%M:%S.%f" )[:23] + "Z",
                        "end_time": (pd.Timestamp(start_time) + pd.to_timedelta( event.end / sampling_rate, unit="s")).strftime( "%Y-%m-%dT%H:%M:%S.%f" )[:23] + "Z",
                        "variant": variant_to_dict(event.variant),
                        "values": [v for v in event.values] if event.values is not None else None,
                        "lengths": [l for l in event.lengths] if event.lengths is not None else None,
                    }
                    for event in events
                ]
            }
            for signal_name, events in ground_truth.items()
        },
    }
    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved Ground Truth: {out_path}")


def save_synthetic_signal(signals: dict[str, np.ndarray], ground_truth: dict[str, list[GroundTruthEvent]], file_name: str, baseline_value: float, noise_sigma: float | None, baseline_drift: float | None, sampling_rate: float = 1, start_time: str = "2025-01-01T00:00:00Z"):
    """
    Convert generated synthetic signal(s) to csv
    """

    folder_name = SET

    # --------------------------------------------
    # Build dataframe
    # --------------------------------------------
    df = build_synthetic_dataframe(signals=signals, sampling_rate=sampling_rate, start_time=start_time,)

    # --------------------------------------------
    # Generate column metadata
    # --------------------------------------------
    columns = generate_columns(df, file_name, folder_name)

    out_csv = OUTPUT_DIR / f"{file_name}.csv"
    out_config = OUTPUT_DIR / f"{file_name}.columns.json"

    # --------------------------------------------
    # Save CSV
    # --------------------------------------------
    df.to_csv(out_csv, index=False, sep=";",)

    # --------------------------------------------
    # Save column configuration
    # --------------------------------------------
    with open(out_config, "w") as f:
        json.dump({"columns": columns}, f, indent=2,)

    # --------------------------------------------
    # Save series IDs
    # --------------------------------------------
    save_series_ids(columns, file_name)

    # --------------------------------------------------------
    # Save ground truth
    # --------------------------------------------------------
    save_ground_truth(ground_truth=ground_truth, file_name=file_name, signal_length=len(df), sampling_rate=sampling_rate, baseline_value=baseline_value, noise_sigma=noise_sigma, baseline_drift=baseline_drift, start_time=start_time)

    print(f"Saved CSV:    {out_csv}")
    print(f"Saved Config: {out_config}")

    return df