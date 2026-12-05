"""
Pattern library.

A pattern is defined by:
    values
        The value (additive deviations from the background signal) at each control point.
    lengths
        The number of time steps between consecutive control points.

For example:
    values  = [0, 1, 0]
    lengths = [20, 20]
    represents:
        0 -------- 1 -------- 0
          20 steps   20 steps

The actual shape between the control points is determined by the selected interpolation method.
"""


from typing import TypedDict, NotRequired
from src.timeseries_generator.interpolators import Interpolation, SegmentInterpolation, SplineInterpolation


class PatternConfig(TypedDict):
    """
    Definition of a single pattern.

    Interpolation, if present, determines how the control points are joined to construct the pattern.
    """
    values: list[float]
    lengths: list[int]
    interpolation: NotRequired[Interpolation]


BASIC_PATTERNS: dict[str, PatternConfig] = {
    "peak": {
        "values": [0, 1, 0],
        "lengths": [20, 20],
        "interpolation": SegmentInterpolation("cosine")
    },
    "valley": {
        "values": [0, -1, 0],
        "lengths": [20, 20],
        "interpolation": SegmentInterpolation("cosine")
    },
    "plateau": {
        "values": [0, 1, 1, 0],
        "lengths": [20, 20, 20],
        "interpolation": SegmentInterpolation("cosine")
    },
    "m": {
        "values": [0, 1, 0.5, 1, 0],
        "lengths": [20, 20, 20, 20],
        "interpolation": SegmentInterpolation("cosine")
    },
    "w": {
        "values": [0, -1, -0.5, -1, 0],
        "lengths": [20, 20, 20, 20],
        "interpolation": SegmentInterpolation("cosine")
    }
}

