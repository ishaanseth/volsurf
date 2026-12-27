"""Types of the C++ extension (bindings/module.cpp)."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

GREEKS: tuple[str, ...]

class HestonParams:
    def __init__(self, v0: float, kappa: float, vbar: float, xi: float, rho: float) -> None: ...

class FitConfig:
    huber: float
    grid_width: float
    penalty_points: int
    wing_width: float
    check_points: int
    check_margin: float
    penalty: float
    g_margin: float
    gap_margin: float
    repair_step: float
    def __init__(self) -> None: ...

def inverse_price(
    forward: ArrayLike, strike: ArrayLike, t: ArrayLike, sigma: ArrayLike, is_call: ArrayLike, threads: int = ...
) -> NDArray[np.float64]: ...
def implied_vol(
    forward: ArrayLike, strike: ArrayLike, t: ArrayLike, coin_price: ArrayLike, is_call: ArrayLike, threads: int = ...
) -> NDArray[np.float64]: ...
def greeks(
    forward: ArrayLike, strike: ArrayLike, t: ArrayLike, sigma: ArrayLike, is_call: ArrayLike, threads: int = ...
) -> NDArray[np.float64]: ...
def heston_price(*args: Any, **kwargs: Any) -> NDArray[np.float64]: ...
def heston_mc(*args: Any, **kwargs: Any) -> Any: ...
def fit_snapshots(
    snap_start: ArrayLike,
    cell_start: ArrayLike,
    t: ArrayLike,
    k: ArrayLike,
    vol: ArrayLike,
    weight: ArrayLike,
    config: FitConfig = ...,
    free: bool = ...,
    constrained: bool = ...,
    threads: int = ...,
) -> dict[str, NDArray[Any]]: ...
