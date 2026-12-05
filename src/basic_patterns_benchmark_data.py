import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.timeseries_generator.io_utils import save_synthetic_signal, safe
from src.timeseries_generator.pattern_builder import (PatternEmbedding, PatternVariant,)
from src.timeseries_generator.pattern_definitions import (BASIC_PATTERNS,)
from src.timeseries_generator.plotting import plot_full_signal, plot_local_windows
from src.timeseries_generator.signal_generator import (generate_signal_from_embeddings, add_gaussian_noise,)


# ============================================================
# Configuration
# ============================================================

RNG = np.random.default_rng(42)

SIGNAL_LENGTH = 65000
SIGNAL_SAMPLING_RATE = 1.0
SIGNAL_BASELINE_VALUE = 0.0

NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20,]

PATTERN_NAMES = ["peak", "valley", "plateau", "w", "m",]
N_OCCURRENCES = 125
START_POSITION = 300
POSITION_STEP = 120

AMPLITUDE_SCALES = [0.5, 0.75, 1.0, 1.5, 1.75, ]

UNIFORM_TIME_SCALES = [0.5, 0.75, 1.0, 1.5, 1.75,]

VALUE_JITTER_SCALES = [0.05, 0.10, 0.25, 0.5,]

LENGTH_JITTER_SCALES = [0.05, 0.10, 0.25, 0.5,]

# path to generated plots
OUTPUT_DIR = Path("plots/basic_patterns_benchmark_visual_check")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# BENCHMARK_LEVELS = {
#     "easy": 50,
#     "medium": 100,
#     "hard": 200,
#     "stress": 300,
# }
# scale_factor = N_OCCURRENCES / 300


# ============================================================
# Non-uniform temporal variants
# ============================================================

def generate_non_uniform_time_scales(base_lengths: list[int],) -> list[list[int]]:
    """
    Generate controlled non-uniform temporal variants.

    The total duration is kept approximately equal to the base
    pattern duration while redistributing time between segments.

    For example:
        [20, 20]

    becomes variants such as:
        [10, 30]
        [15, 25]
        [18, 22]
        [22, 18]
        [25, 15]
        [30, 10]
    """

    n_segments = len(base_lengths)
    total_length = sum(base_lengths)

    if n_segments == 2:
        ratios = [
            [0.25, 0.75],
            [0.375, 0.625],
            [0.45, 0.55],
            [0.55, 0.45],
            [0.625, 0.375],
            [0.75, 0.25],
        ]

    elif n_segments == 3:
        ratios = [
            [0.50, 0.25, 0.25],
            [0.25, 0.50, 0.25],
            [0.25, 0.25, 0.50],
            [0.40, 0.20, 0.40],
            [0.20, 0.60, 0.20],
            [0.40, 0.40, 0.20],
        ]

    elif n_segments == 4:
        ratios = [
            [0.40, 0.20, 0.20, 0.20],
            [0.20, 0.40, 0.20, 0.20],
            [0.20, 0.20, 0.40, 0.20],
            [0.20, 0.20, 0.20, 0.40],
            [0.35, 0.15, 0.35, 0.15],
            [0.15, 0.35, 0.15, 0.35],
            [0.30, 0.20, 0.20, 0.30],
            [0.20, 0.30, 0.30, 0.20],
        ]

    else:
        raise ValueError(f"No non-uniform temporal variants defined for "f"{n_segments} segments")

    variants = []

    for ratio in ratios:
        lengths = [
            max(2, int(round(total_length * r)))
            for r in ratio
        ]

        # correct rounding so total duration stays exactly equal to the original total
        difference = total_length - sum(lengths)

        lengths[-1] += difference

        if lengths[-1] < 2:
            continue

        variants.append(lengths)

    print(variants)

    return variants


# ============================================================
# Variant pool
# ============================================================

def build_variant_pool(pattern_name: str, rng: np.random.Generator, n_occurrences: int = N_OCCURRENCES,) -> list[PatternVariant]:
    base_lengths = BASIC_PATTERNS[pattern_name]["lengths"]
    non_uniform_variants = generate_non_uniform_time_scales(base_lengths)

    variants: list[PatternVariant] = []

    # --------------------------------------------------------
    # controlled amplitude variants
    # 5 scales x 10 = 50 occurrences
    # --------------------------------------------------------
    for scale in AMPLITUDE_SCALES:
        for _ in range(5): # for _ in range(10):
            variants.append(
                PatternVariant(amplitude_scale=scale)
            )

    # --------------------------------------------------------
    # controlled uniform temporal variants
    # 5 scales x 10 = 50 occurrences
    # --------------------------------------------------------
    for scale in UNIFORM_TIME_SCALES:
        for _ in range(5): # for _ in range(10):
            variants.append(
                PatternVariant(uniform_time_scale=scale)
            )

    # --------------------------------------------------------
    # controlled non-uniform temporal variants
    # 6 variants x 6 = 36 occurrences for 2/3-segment patterns
    # 8 variants x 5 = 40 occurrences for 4-segment patterns
    # we fill approximately 40 occurrences here
    # --------------------------------------------------------
    repetitions = max(1, 20 // len(non_uniform_variants)) # max(1, 40 // len(non_uniform_variants))
    for lengths in non_uniform_variants:
        for _ in range(repetitions):
            variants.append(
                PatternVariant(lengths_override=lengths)
            )

    # --------------------------------------------------------
    # control point value jitter variants
    # 2 scales x 10 = 20 occurrences
    # --------------------------------------------------------
    for scale in VALUE_JITTER_SCALES:
        for _ in range(5): # for _ in range(10)
            variants.append(
                PatternVariant(value_jitter_scale=scale)
            )

    # --------------------------------------------------------
    # segment length jitter variant
    # 2 scales x 10 = 20 occurrences
    # --------------------------------------------------------
    for scale in LENGTH_JITTER_SCALES:
        for _ in range(5): # for _ in range(10):
            variants.append(
                PatternVariant(length_jitter_scale=scale)
            )

    print(f"after single variants: {len(variants)}")

    # --------------------------------------------------------
    # multiple distortions combined variants
    # --------------------------------------------------------
    while len(variants) < n_occurrences:
        variants.append(
            PatternVariant(
                amplitude_scale=float(rng.choice(AMPLITUDE_SCALES)),
                uniform_time_scale=float(rng.choice(UNIFORM_TIME_SCALES)),
                value_jitter_scale=float(rng.choice(VALUE_JITTER_SCALES)),
                length_jitter_scale=float(rng.choice(LENGTH_JITTER_SCALES)),
            )
        )

    print(f"after combined variants: {len(variants)}")

    # if the controlled variants produced slightly more than requested, truncate to exactly n_occurrences
    variants = variants[:n_occurrences]
    print(f"after truncating: {len(variants)}")

    # --------------------------------------------------------
    # randomize placement of variants
    # --------------------------------------------------------
    rng.shuffle(variants)

    return variants


# ============================================================
# Build embeddings
# ============================================================

def build_embeddings(pattern_name: str, rng: np.random.Generator, n_occurrences: int = N_OCCURRENCES,) -> list[PatternEmbedding]:

    variants = build_variant_pool(pattern_name=pattern_name, rng=rng, n_occurrences=n_occurrences,)

    embeddings = []
    for i, variant in enumerate(variants):
        # position = START_POSITION + i * POSITION_STEP
        embeddings.append(
            PatternEmbedding(pattern_name=pattern_name, variant=variant,)
        )

    return embeddings


# ============================================================
# Generate one benchmark for one pattern
# ============================================================

def generate_pattern_benchmark(pattern_name: str, rng: np.random.Generator, ):
    print(f"\nGenerating benchmark for: {pattern_name}")

    embeddings = build_embeddings(pattern_name=pattern_name, rng=rng,)
    print(f"Number of occurrences: {len(embeddings)}")

    # --------------------------------------------------------
    # generate one clean underlying signal
    # --------------------------------------------------------

    clean_signal, ground_truth = generate_signal_from_embeddings(embeddings=embeddings, signal_length=SIGNAL_LENGTH, baseline_value=SIGNAL_BASELINE_VALUE, rng=rng,)

    # --------------------------------------------------------
    # add different noise levels
    # --------------------------------------------------------

    signals = {}
    for sigma in NOISE_LEVELS:
        column_name = f"noise_{sigma:.2f}"

        if sigma == 0.0:
            signals[column_name] = clean_signal.copy()
        else:
            signals[column_name] = add_gaussian_noise(clean_signal, sigma=sigma, rng=rng,)
    return signals, ground_truth, embeddings



# ============================================================
# Print variant summary
# ============================================================

def print_variant_summary(pattern_name: str, embeddings: list[PatternEmbedding],):
    print(f"\nVariant summary: {pattern_name}")

    unmodified = 0
    amplitude_only = 0
    uniform_time_only = 0
    non_uniform_time_only = 0
    value_jitter_only = 0
    length_jitter_only = 0
    combinations = 0

    for embedding in embeddings:
        v = embedding.variant

        has_amplitude = v.amplitude_scale != 1.0
        has_uniform_time = v.uniform_time_scale != 1.0
        has_non_uniform_time = v.lengths_override is not None
        has_value_jitter = v.value_jitter_scale > 0
        has_length_jitter = v.length_jitter_scale > 0

        n_variations = sum([
            has_amplitude,
            has_uniform_time,
            has_non_uniform_time,
            has_value_jitter,
            has_length_jitter,
        ])

        if n_variations == 0:
            unmodified += 1

        if has_non_uniform_time:
            non_uniform_time_only += 1
        elif has_value_jitter and not (
            has_amplitude
            or has_uniform_time
            or has_length_jitter
        ):
            value_jitter_only += 1
        elif has_length_jitter and not (
            has_amplitude
            or has_uniform_time
            or has_value_jitter
        ):
            length_jitter_only += 1
        elif has_amplitude and not (
            has_uniform_time
            or has_value_jitter
            or has_length_jitter
        ):
            amplitude_only += 1
        elif has_uniform_time and not (
            has_amplitude
            or has_value_jitter
            or has_length_jitter
        ):
            uniform_time_only += 1
        elif n_variations > 1:
            combinations += 1

    print(f"  unmodified:               {unmodified}")
    print(f"  amplitude only:           {amplitude_only}")
    print(f"  uniform time only:        {uniform_time_only}")
    print(f"  non-uniform time only:    {non_uniform_time_only}")
    print(f"  value jitter only:        {value_jitter_only}")
    print(f"  length jitter only:       {length_jitter_only}")
    print(f"  combinations:             {combinations}")
    print(f"  total:                    {len(embeddings)}")




def main():

    all_benchmarks = {}

    for pattern_name in PATTERN_NAMES:

        # Use a fresh RNG for each pattern so the benchmark
        # remains reproducible.
        # pattern_rng = np.random.default_rng(
        #     42 + PATTERN_NAMES.index(pattern_name)
        # )
        pattern_rng = RNG

        signals, ground_truth, embeddings = (
            generate_pattern_benchmark(
                pattern_name=pattern_name,
                rng=pattern_rng,
            )
        )

        print_variant_summary(
            pattern_name,
            embeddings,
        )

        total_pattern_samples = 0

        for gt in ground_truth:
            total_pattern_samples += (gt.end - gt.start)
        occupancy = total_pattern_samples / SIGNAL_LENGTH
        print(f"Occupancy = {occupancy:.2%}")

        gaps = []

        for i in range(1, len(ground_truth)):
            prev = ground_truth[i - 1]
            curr = ground_truth[i]
            gaps.append(curr.start - prev.end)
        print(f"Mean gap: {np.mean(gaps):.1f}")
        print(f"Min gap : {np.min(gaps):.1f}")
        print(f"Max gap : {np.max(gaps):.1f}")

        # full signal visual check
        plot_full_signal(pattern_name=pattern_name, signals=signals, output_dir=OUTPUT_DIR,)
        # some random event occurrences visual check
        plot_local_windows(pattern_name=pattern_name, signals=signals, ground_truth=ground_truth, signal_length=SIGNAL_LENGTH,
                           output_dir=OUTPUT_DIR, rng=pattern_rng, n_windows=5,)

        all_benchmarks[pattern_name] = {
            "signals": signals,
            "ground_truth": ground_truth,
            "embeddings": embeddings,
        }

    # ============================================================
    # save one csv per noise level
    # ============================================================

    for sigma in NOISE_LEVELS:

        noise_column = f"noise_{sigma:.2f}"
        file_name = f"noise_{safe(sigma)}"

        signals = {}
        ground_truth = {}

        for pattern_name in PATTERN_NAMES:
            signals[pattern_name] = (all_benchmarks[pattern_name]["signals"][noise_column])
            ground_truth[pattern_name] = (all_benchmarks[pattern_name]["ground_truth"])

            save_synthetic_signal(
                signals=signals,
                ground_truth=ground_truth,
                file_name=file_name,
                baseline_value=SIGNAL_BASELINE_VALUE,
                noise_sigma=sigma,
                baseline_drift=None,
                sampling_rate=SIGNAL_SAMPLING_RATE,
                start_time="2026-01-01T00:00:00Z",
            )


    print("\n========================================")
    print("Benchmark generation complete")
    print("========================================")
    print(f"Plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()