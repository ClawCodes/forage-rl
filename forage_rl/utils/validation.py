"""Small validation helpers shared across configuration and agents."""

from math import isfinite
from numbers import Integral, Real


def require_positive_int(name: str, value: int) -> None:
    """Require an integer greater than zero."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def require_non_negative_int(name: str, value: int) -> None:
    """Require an integer greater than or equal to zero."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")


def require_positive_float(name: str, value: float) -> None:
    """Require a finite numeric value greater than zero."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}.")

    numeric_value = float(value)
    if not isfinite(numeric_value) or numeric_value <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}.")


def require_float_range(
    name: str,
    value: float,
    *,
    minimum: float,
    maximum: float,
    include_minimum: bool = True,
    include_maximum: bool = True,
) -> None:
    """Require a finite numeric value inside a configurable range."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite float, got {value!r}.")

    numeric_value = float(value)
    if not isfinite(numeric_value):
        raise ValueError(f"{name} must be a finite float, got {value!r}.")

    minimum_ok = numeric_value >= minimum if include_minimum else numeric_value > minimum
    maximum_ok = numeric_value <= maximum if include_maximum else numeric_value < maximum
    if not minimum_ok or not maximum_ok:
        lower_bracket = "[" if include_minimum else "("
        upper_bracket = "]" if include_maximum else ")"
        raise ValueError(
            f"{name} must be in range "
            f"{lower_bracket}{minimum}, {maximum}{upper_bracket}, got {value!r}."
        )
