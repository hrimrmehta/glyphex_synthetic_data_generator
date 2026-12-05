"""
Interpolation functions used to construct a pattern.

Segment interpolation:
    Every interpolator in SEGMENT_INTERPOLATORS:
        - Receives a start and end value (a pair of control points) and the number of samples to generate.
        - Defines a normalized curve s(t), where t runs from 0 to 1.
        - Maps the normalized curve to the requested value range:
            value = start + (end - start) * s(t)
        - Returns exactly n samples, starting at the start value and ending at the end value.

Spline interpolation:
    Interpolators in SPLINE_INTERPOLATORS operate on a full sequence of values (control points) at once, rather than on
    a single pair of control points. See cubic_hermite for details.

Interpolation configuration:
    - SegmentInterpolation describes how individual segments between consecutive control points should be interpolated.
    A single method can be used for all segments, or a list of methods can specify one method per segment.
    - SplineInterpolation describes which spline interpolator should be used for the complete sequence of control points.
"""



from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicHermiteSpline



@dataclass(frozen=True)
class SegmentInterpolation:
    """
    Configuration for segment-by-segment interpolation.

    methods describes the interpolation method name, or a list of method names specifying one method per segment.
    Defaults to linear interpolation.
    """
    interpolator_names: str | list[str] = "linear"


@dataclass(frozen=True)
class SplineInterpolation:
    """
    Configuration for spline interpolation.

    method describes the name of the interpolation method.
    Defaults to cubic Hermite.
    """
    interpolator_name: str = "cubic_hermite"


Interpolation = SegmentInterpolation | SplineInterpolation



def linear(start: float, end: float, n: int) -> np.ndarray:
    """Linear interpolation:

    s(t) = t

    The total change from start to end is distributed evenly across all samples.
    Therefore, the change (gradient) between consecutive samples is constant throughout the segment.
    """
    return np.linspace(start, end, n)


def ease_in(start: float, end: float, n: int) -> np.ndarray:
    """Ease-in interpolation:

    s(t) = t^2

    The movement of the curve begins slowly and becomes progressively faster towards the end.
    Therefore, the change (gradient) between consecutive samples increases over time.
    """
    t = np.linspace(0, 1, n)
    return start + (end - start) * t ** 2


def ease_out(start: float, end: float, n: int) -> np.ndarray:
    """Ease-out interpolation:

    s(t) = 1 - (1 - t)^2

    The movement of the curve begins quickly and becomes progressively slower towards the end.
    Therefore, the change (gradient) between consecutive samples decreases over time.
    """
    t = np.linspace(0, 1, n)
    return start + (end - start) * (1 - (1 - t) ** 2)


def exponential_rise(start: float, end: float, n: int, alpha: float = 4) -> np.ndarray:
    """Exponential rise:

    s(t) = (e^(alpha * t) - 1) / (e^alpha - 1)

    Gradients increase rapidly over time: starts out as almost flat, then rises rapidly.

    `alpha` sets how extreme the curve is.

    See, for example, s(0.5) (progress at the time-midpoint) for different `alpha` values:
        - `alpha` = 1: s(0.5) ~= 0.42  (close to linear, already 42% done by the midpoint)
        - `alpha` = 4: s(0.5) ~= 0.13  (only 13% done by the midpoint, most change near the end)
        - `alpha` = 8: s(0.5) ~= 0.02  (barely moves until near the very end, then jumps)
    So:
        - larger `alpha` means flatter start, more sudden/violent finish.
        - smaller `alpha` (towards 0) means curve approaches a straight line (linear).
    """
    t = np.linspace(0, 1, n)
    s = np.exp(alpha * t) - 1
    s /= s.max()
    return start + (end - start) * s


def exponential_fall(start: float, end: float, n: int, alpha: float = 4) -> np.ndarray:
    """Exponential fall:

    s(t) = (1 - e^(-alpha * t)) / (1 - e^(-alpha))

    Gradients decrease rapidly over time: changes rapidly near the beginning, then progressively slows toward the end.

    `alpha` sets how extreme the curve is.

    See, for example, s(0.5) (progress at the time-midpoint) for different `alpha` values:
        - `alpha` = 1: s(0.5) ~= 0.58  (close to linear, already 58% done by the midpoint)
        - `alpha` = 4: s(0.5) ~= 0.87  (already 87% done by the midpoint, rest is a long flat tail)
        - `alpha` = 8: s(0.5) ~= 0.98  (almost all movement happens right at the start)
    So:
        - larger `alpha` means sudden jump near the start, long flat tail after.
        - smaller `alpha` (towards 0) means curve approaches a straight line (linear).
    """
    t = np.linspace(0, 1, n)
    s = 1 - np.exp(-alpha * t)
    s /= s.max()
    return start + (end - start) * s


def sigmoid(start: float, end: float, n: int) -> np.ndarray:
    """Sigmoid interpolation:

    s(t) = 1 / (1 + e^-t), evaluated over t in [-6, 6] and normalized to [0, 1].

    Small gradients near the start, increasing toward the middle (largest gradient around the midpoint), then decreasing
    again near the end. S-shaped transition (slow, then fast, then slow again), similar in spirit to `cosine` but with
    a sharper, more linear-looking middle section.
    """
    t = np.linspace(-6, 6, n)
    s = 1 / (1 + np.exp(-t))
    s = (s - s.min()) / (s.max() - s.min())
    return start + (end - start) * s


def cosine(start: float, end: float, n: int) -> np.ndarray:
    """Cosine interpolation:

    s(t) = (1 - cos(pi * t)) / 2

    Gradients smoothly increase, reach a maximum around the middle, then smoothly decrease.
    Smooth, symmetric slow, then fast, then slow again transition around the midpoint.
    """
    t = np.linspace(0, 1, n)
    s = 0.5 * (1 - np.cos(np.pi * t))
    return start + (end - start) * s


def smooth_step(start: float, end: float, n: int) -> np.ndarray:
    """Smooth-step interpolation:

    s(t) = 6t^5 - 15t^4 + 10t^3

    Satisfies s(0)=0, s(1)=1 and both the first and second derivatives are zero at t=0 and t=1.
    Starts and ends particularly smoothly (smoother than `cosine`) at the endpoints, accelerating toward the middle.
    """

    t = np.linspace(0, 1, n)
    s = 6*t**5 - 15*t**4 + 10*t**3
    return start + (end - start) * s


SEGMENT_INTERPOLATORS = {
    "linear": linear,
    "ease_in": ease_in,
    "ease_out": ease_out,
    "exponential_rise": exponential_rise,
    "exponential_fall": exponential_fall,
    "sigmoid": sigmoid,
    "cosine": cosine,
    "smooth_step": smooth_step,
}


def cubic_hermite(values: list[float], lengths: list[int]) -> np.ndarray:
    """Cubic Hermite spline through a sequence of values (control points), with zero derivative imposed at every
    point (i.e. the pattern eases in and out at each value, similar in spirit to `cosine` but computed globally across
    the whole sequence rather than one segment at a time).

    Unlike the functions in SEGMENT_INTERPOLATORS, this does not take a single (start, end, n) segment.
    Instead, it takes the full list of values (control points) to pass through, plus the integer
    sample-length of each segment between consecutive values, and returns one continuous curve through all of
    them in a single call.

    :param values: values (control points) the curve must pass through, in order.
    :param lengths: number of samples between each pair of consecutive values (control lengths); len(lengths) == len(values) - 1.
    :return: array of length sum(lengths) + 1 spanning all control points.
    """
    x = [0]
    for l in lengths:
        x.append(x[-1] + l)
    x = np.array(x)
    y = np.array(values)
    dydx = np.zeros(len(y))
    interpolator = CubicHermiteSpline(x, y, dydx)
    t = np.arange(x[-1] + 1)
    return interpolator(t)


SPLINE_INTERPOLATORS = {
    "cubic_hermite": cubic_hermite,
}