"""Runtime timeout settings shared by the MSB agent and case runner."""

import math
import os


def timeout_seconds(name: str, default: float) -> float:
    """Read a positive, finite timeout after the caller has loaded its .env."""
    raw = os.environ.get(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive, finite number of seconds") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive, finite number of seconds")
    return value
