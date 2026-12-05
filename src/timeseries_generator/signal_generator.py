"""
Assembles a full synthetic time series ("signal") by:
  1. starting from a flat background,
  2. embedding one or more instances of a pattern into it,
  3. optionally adding Gaussian noise,
  4. optionally adding a linear baseline drift.

Also provides distortion-strength metrics (SNR, MAE, total variation) to report/compare how strong the added noise
actually is relative to the clean signal.
"""



from dataclasses import dataclass
import numpy as np
from numpy.random import Generator
from src.timeseries_generator.pattern_builder import build_pattern, generate_pattern_variant, PatternVariant, PatternEmbedding
from src.timeseries_generator.pattern_definitions import BASIC_PATTERNS, PatternConfig


@dataclass
class GroundTruthEvent:
    """
    Ground truth for one pattern occurrence in the generated signal.
    """
    pattern_name: str
    start: int
    end: int
    length: int
    variant: PatternVariant
    values: list[float] | None = None  # actual control-point values after all modifications
    lengths: list[int] | None = None  # actual segment lengths after all modifications

DEFAULT_BASELINE_VALUE: float = 0
DEFAULT_SIGNAL_LENGTH: int = 3000

# ============================================================
# BACKGROUND SIGNAL GENERATOR
# ============================================================

def flat_background(length:int = DEFAULT_SIGNAL_LENGTH, value: float = DEFAULT_BASELINE_VALUE) -> np.ndarray:
    """
    Create a constant-value background signal of the given length.
    """
    return np.ones(length) * value


# ============================================================
# PATTERN EMBEDDER
# ============================================================

def embed_pattern(signal: np.ndarray, pattern: np.ndarray, start: int) -> np.ndarray:
    """
    Add 'pattern' into 'signal' starting at index 'start' (in place, additive).
    """
    end = start + len(pattern)
    if start < 0 or end > len(signal):
        raise ValueError(f"Pattern interval [{start}, {end}] does not fit in signal of length {len(signal)}")
    signal[start:end] += pattern
    return signal



# ------------------------------------------------------------
# NOISE GENERATOR
# ------------------------------------------------------------

def add_gaussian_noise(signal: np.ndarray, sigma: float = 0.05, rng: Generator | None = None) -> np.ndarray:
    """
    Add i.i.d. Gaussian noise ~ N(0, sigma^2) to the signal.
    e.g. sigma = 0.05 means ~68% of noise values fall within ±0.05, ~95% within ±0.10, and ~99.7% within ±0.15.
    """
    if rng is None:
        rng = np.random.default_rng()
    noisy = signal.copy()
    noisy += rng.normal(0, sigma, len(signal))
    return noisy


def compute_snr(signal: np.ndarray, noisy_signal: np.ndarray) ->  float:
    """
    Signal-to-noise ratio in dB between a clean signal and its noisy version.
    """
    noise = noisy_signal - signal
    signal_power = np.mean(signal**2)
    noise_power = np.mean(noise**2)
    if noise_power == 0:
        return np.inf
    return 10 * np.log10(signal_power / noise_power)


def compute_mae(signal: np.ndarray, noisy_signal: np.ndarray) ->  float:
    """
    Mean absolute error between a clean signal and its noisy version.
    """
    return np.mean(np.abs(noisy_signal - signal))


def compute_mae_ratio(signal: np.ndarray, noisy_signal: np.ndarray) ->  float:
    """MAE normalized by the clean signal's peak absolute amplitude."""
    error = compute_mae(signal, noisy_signal)
    amplitude = np.max(np.abs(signal))
    return np.nan if amplitude == 0 else (error / amplitude)


def compute_total_variation(signal: np.ndarray) -> float:
    """
    Mean absolute sample-to-sample change - a measure of how "jagged" a
    signal is (noise increases this even when the underlying shape is the same).
    """
    return np.mean(np.abs(np.diff(signal)))



# ------------------------------------------------------------
# BASELINE DRIFT GENERATOR
# ------------------------------------------------------------

def add_baseline_drift(signal: np.ndarray, drift_amount: float = 1.0) -> np.ndarray:
    """
    Add a linear ramp from 0 to 'drift_amount' across the whole signal, simulating slow sensor/baseline drift.
    """
    noisy = signal.copy()
    drift = np.linspace(0, drift_amount, len(signal))
    noisy += drift
    return noisy



def _pattern_config(pattern_name: str) -> PatternConfig:
    """
    Find a pattern in the basic pattern library.
    """
    if pattern_name in BASIC_PATTERNS:
        return BASIC_PATTERNS[pattern_name]
    raise KeyError(f"Unknown pattern: {pattern_name}")


START_POSITION = 100
POSITION_STEP = 120

def generate_signal_from_embeddings(embeddings: list[PatternEmbedding], baseline_value=DEFAULT_BASELINE_VALUE,
                                    signal_length=DEFAULT_SIGNAL_LENGTH, noise_sigma=None, baseline_drift=None,
                                    rng=None):
    """
    Build one full synthetic univariate signal:
        flat background + embedded pattern instances + optional noise + optional baseline drift.

    Each PatternEmbedding in 'embeddings' independently specifies its own name, position and PatternVariant, so instances can be
    identical, share one variant, or each have a completely different amplitude/offset/timing/ jitter combination --
    mix-and-match is just building a list with different PatternVariant values per instance:
        embeddings=[
                PatternInstance("plateau", 100, PatternVariant(amplitude_scale=0.8)),
                PatternInstance("valley", 1000, PatternVariant(offset=0.1)),
                PatternInstance("peak", 1500),  # unmodified copy of the base pattern
        ]
        :param embeddings: explicit list of PatternEmbedding (name + position + variant).
        :param baseline_value: constant value of the flat background.
        :param signal_length: total number of samples in the signal.
        :param noise_sigma: if set, standard deviation of additive Gaussian noise.
        :param baseline_drift: if set, total linear drift added across the signal.
        :param rng: numpy Generator; a fresh default_rng() is created if not provided.
        :return: 1D numpy array of length signal_length and list[GroundTruthEvent] noting exact locations and
        properties of all embedded patterns.
    """
    if rng is None:
        rng = np.random.default_rng()

    # --------------------------------------------------
    # Generate signal background
    # --------------------------------------------------
    signal = flat_background(signal_length, value=baseline_value)

    # --------------------------------------------------
    # Generate and embed each pattern instance
    # --------------------------------------------------
    ground_truth = []
    current_position = START_POSITION
    # minimum_gap = POSITION_STEP
    # total_pattern_length = sum(event.length for event in ground_truth)
    # available_gap_space = (signal_length - START_POSITION - total_pattern_length)
    # raw_gaps = rng.normal(loc=1.0, scale=0.2, size=len(embeddings) - 1)
    # raw_gaps = np.maximum(raw_gaps, 0.1)
    # gaps = (raw_gaps / raw_gaps.sum() * available_gap_space)

    for embedding in embeddings:
        base_config = _pattern_config(embedding.pattern_name)

        instance_config = generate_pattern_variant(base_config, embedding.variant, rng=rng,)

        pattern = build_pattern(instance_config["values"], instance_config["lengths"], instance_config.get("interpolation"))

        if embedding.position is None:
            start = current_position
        else:
            start = embedding.position
        end = start + len(pattern) - 1

        embed_pattern(signal, pattern, start)

        ground_truth.append(
            GroundTruthEvent(pattern_name=embedding.pattern_name, start=start, end=end, length=len(pattern), variant=embedding.variant,
                             values=[v for v in instance_config["values"]], lengths=[l for l in instance_config["lengths"]])
        )

        if embedding.position is None:
            # current_position =  end + minimum_gap
            # current_position = end + int(rng.integers(low=120, high=140))
            expected_gap = (signal_length - START_POSITION) / len(embeddings)
            gap = int(rng.normal(loc=expected_gap * 0.8, scale=expected_gap * 0.15))

            current_position = end + gap

    if noise_sigma is not None:
        signal = add_gaussian_noise(signal, sigma=noise_sigma, rng=rng)

    if baseline_drift is not None:
        signal = add_baseline_drift(signal, drift_amount=baseline_drift)

    return signal, ground_truth

