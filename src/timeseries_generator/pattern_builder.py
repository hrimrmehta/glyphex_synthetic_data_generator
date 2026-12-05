"""
Turns a pattern definition (a list of `values` the pattern must pass through, and the `lengths` of the segments
between them) into an actual numpy array of samples.

Patterns can be constructed using either SegmentInterpolation or SplineInterpolation.
SegmentInterpolation builds each segment independently and allows per-segment control of the interpolation shape.
SplineInterpolation fits a single curve through all control points and emphasizes global smoothness.
"""



import warnings
from dataclasses import dataclass, field
import numpy as np
from numpy.random import Generator
from src.timeseries_generator.interpolators import (SPLINE_INTERPOLATORS, SEGMENT_INTERPOLATORS, SegmentInterpolation,
                                                    Interpolation, SplineInterpolation)
from src.timeseries_generator.pattern_definitions import PatternConfig


@dataclass
class PatternVariant:
    """
    All controls for deriving one instance's {"values", "lengths"} config from a pattern's base config.
    Fields default to a no-op (identical to the base config) so PatternVariant() is always safe to use.

    Deterministic (applied first, in this order):
        - amplitude_scale: multiply every value by a factor.
        - value_offset: shift every value by a constant, after scaling.
        - uniform_time_scale: multiply every segment length by a factor.
        - lengths_override: explicit per-segment lengths, used instead of the base config's own lengths (still subject
          to uniform_time_scale afterward). Use this to pick an entry from patterns.NON_UNIFORM_TIME_SCALES for a
          controlled, non-random per-instance timing variant.
    Random (applied after the deterministic step, independently per call):
        - value_jitter_scale, length_jitter_scale: see jitter_values/jitter_lengths.
        - anchor_endpoints: if True, the first and last values are reset to what they were right after the deterministic
          step above (i.e. after amplitude_scale and offset, but before jitter). This means jitter only affects the
          pattern's interior shape, not whether it reconnects cleanly with the surrounding signal; it does NOT undo
          amplitude_scale/offset.
    """
    amplitude_scale: float = 1.0
    value_offset: float = 0.0
    uniform_time_scale: float = 1.0
    lengths_override: list[int] | None = None # controlled / deterministic non-uniform time scale
    value_jitter_scale: float = 0.0
    length_jitter_scale: float = 0.0
    anchor_endpoints: bool = True


@dataclass
class PatternEmbedding:
    """
    One embedding of a pattern: where it sits in the signal, and how its shape should be varied from the pattern's base
    config.
    `variant` defaults to an unmodified PatternVariant, so PatternInstance(position=100) alone gives an identical copy
    of the base pattern at that position.
    """
    pattern_name: str
    position: int | None = None
    variant: PatternVariant = field(default_factory=PatternVariant)


# ------------------------------------------------------------------
# Pattern-variant helpers: apply distortions to a pattern definition
# (not the rendered signal) before building it.
# ------------------------------------------------------------------

def scale_lengths(lengths: list[int], factor: float) -> list[int]:
    """
    Uniformly stretch or compress every segment's length by 'factor'.
    Note: For non-uniform (per-segment) time scaling, vary segment 'lengths' directly in the pattern library.
    """
    return [max(2, int(l * factor)) for l in lengths]


def scale_values(values: list[float], factor: float) -> list[float]:
    """
    Uniformly scale every control point's value by 'factor'.
    """
    return [v * factor for v in values]


def offset_values(values: list[float], offset: float) -> list[float]:
    """
    Shift every control point's value by a constant offset (vertical shift).
    """
    return [v + offset for v in values]


def jitter_lengths(lengths: list[int], scale: float = 0.3, rng: Generator | None = None) -> list[int]:
    """
    Randomly (independently) stretch or compress each segment's length.
    Note: For controlled variant, vary the segment 'lengths' directly in the pattern library.
    """
    if rng is None:
        rng = np.random.default_rng()
    return [max(2, int(l * rng.uniform(1 - scale, 1 + scale))) for l in lengths]


def jitter_values(values: list[float], scale: float = 0.3, rng: Generator | None = None) -> list[float]:
    """
    Randomly (independently) scale each control point's value.
    """
    if rng is None:
        rng = np.random.default_rng()
    return [v * rng.uniform(1 - scale, 1 + scale) for v in values]


# ------------------------------------------------------------------
# Pattern-variant definition/config generator
# ------------------------------------------------------------------

def generate_pattern_variant(pattern_config: PatternConfig, variant: PatternVariant, rng: Generator | None = None) -> PatternConfig:
    """
    Derive a new {"values", "lengths"} pattern config from a base config by applying the deterministic and/or random
    transformations described in 'variant'.
    This is the single entry point for building a pattern instance's config -- deterministic-only, random-only,
    both combined, or neither (PatternVariant()) are all just different field values on the same object.

    :param pattern_config: source {"values", "lengths"} config to derive from; not mutated.
    :param variant: see PatternVariant for the full set of controls.
    :param rng: numpy Generator used for jitter; a fresh default_rng() is created if not provided.
                Unused if both jitter scales are 0.
    :return: a new PatternConfig.
    """
    if rng is None:
        rng = np.random.default_rng()

    values = list(pattern_config["values"])

    if variant.lengths_override is not None:
        lengths = list(variant.lengths_override)
    else:
        lengths = list(pattern_config["lengths"])

    values = scale_values(values, variant.amplitude_scale)
    # values = offset_values(values, variant.value_offset)
    lengths = scale_lengths(lengths, variant.uniform_time_scale)

    if variant.value_jitter_scale > 0:
        values = jitter_values(values, scale=variant.value_jitter_scale, rng=rng)

    if variant.length_jitter_scale > 0:
        lengths = jitter_lengths(lengths, scale=variant.length_jitter_scale, rng=rng)

    if variant.anchor_endpoints:
        values[0] = pattern_config["values"][0]
        values[-1] = pattern_config["values"][-1]

    return {
        **pattern_config,
        "values": values,
        "lengths": lengths,
    }


# ------------------------------------------------------------------
# Pattern builder
# ------------------------------------------------------------------

def build_pattern(values: list[float], lengths: list[int], interpolation: Interpolation | None = None) -> np.ndarray:
    """
    Build one pattern (a 1D numpy array) from `values` and the `lengths` of the segments between them.
    The interpolation configuration determines whether segments are interpolated independently or a single spline is
    fitted through all control points.

    :param values: control points the pattern passes through, e.g. [0, 1, 0] for a peak.
    :param lengths: number of samples in each segment. len(lengths) == len(values) - 1.
    :param interpolation: Interpolation configuration. If omitted, linear segment interpolation is used
    """
    if len(values) != len(lengths) + 1:
        raise ValueError("Number of values must equal number of lengths + 1")

    if interpolation is None:
        interpolation = SegmentInterpolation()

    # spline-based interpolation:
    if isinstance(interpolation, SplineInterpolation):
        interpolator_name = interpolation.interpolator_name
        if interpolator_name not in SPLINE_INTERPOLATORS:
            warnings.warn(f"Ignoring invalid spline interpolator specification "f"{interpolator_name!r}; using 'cubic_hermite' instead.")
            interpolator_name = "cubic_hermite"
        interpolator = SPLINE_INTERPOLATORS[interpolator_name]
        return interpolator(values, lengths)

    # segment-based interpolation:
    if isinstance(interpolation, SegmentInterpolation):
        interpolator_names = interpolation.interpolator_names
        if isinstance(interpolator_names, str):
            if interpolator_names not in SEGMENT_INTERPOLATORS:
                warnings.warn(f"Ignoring invalid segment interpolator specification "f"{interpolator_names!r}; using 'linear' instead.")
                interpolator_names = "linear"
            interpolator_names = [interpolator_names] * len(lengths)

        if len(interpolator_names) != len(lengths):
            raise ValueError("Number of interpolators must equal number of segments")

        invalid_interpolator_names = [i for i in interpolator_names if i not in SEGMENT_INTERPOLATORS]
        if invalid_interpolator_names:
            raise ValueError(f"Unknown interpolator(s): {invalid_interpolator_names}. " f"Available: {list(SEGMENT_INTERPOLATORS)}")

        segments = []
        for i in range(len(lengths)):
            interpolator_name = interpolator_names[i]
            interpolator = SEGMENT_INTERPOLATORS[interpolator_name]
            start = values[i]
            end = values[i + 1]
            # Generate length + 1 points so that both endpoints exist.
            segment = interpolator(start, end, lengths[i] + 1,)
            if i < len(lengths) - 1:
                # The endpoint is the starting point of the next segment, so remove it here to avoid duplicating samples
                # Drop the last sample of every segment except the final one, so consecutive segments don't duplicate the
                # shared control point
                segment = segment[:-1]
            segments.append(segment)
        return np.concatenate(segments)
