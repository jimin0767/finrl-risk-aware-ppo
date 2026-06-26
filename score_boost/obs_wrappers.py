"""
Stationary observation transform for the FinRL StockTradingEnv (Track 1).

WHY: raw price *levels* are non-stationary across years. The 2013-2018 training
normalization saturates on 2019-2023 data (measured: 46% of tickers' avg prices
beyond 5sigma, ~10% clipped at clip_obs=10), so the price feature block goes
partly blind on unseen/hidden windows.

FIX: apply a stateless, elementwise compressive transform to the level-valued
parts of the observation (cash + per-ticker prices) so their cross-era variance
shrinks and normalization stays informative. log1p maps the 2..1400 price range
to ~1.1..7.2 and the ~1e6 cash to ~13.8.

CRITICAL CONSTRAINT: at grade time submission.py receives ONLY the raw 505-dim
vector (no dataframe). So the transform must be reconstructable from the obs
alone. log1p is a pure elementwise function -> identical at train and inference.

State layout (505 = 1 + 2*84 + 4*84):
  [0]            cash                      -> log1p
  [1 .. 84]      close prices (per ticker) -> log1p
  [85 .. 168]    share holdings            -> leave (policy-controlled, can be 0/neg)
  [169 .. 504]   4 indicators * 84         -> leave (bounded oscillators)

The same function is used by the training ObservationWrapper and by submission.py.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    _HAS_GYM = True
except Exception:  # submission.py imports only the function, not the wrapper
    _HAS_GYM = False


def stationary_transform(obs, stock_dim: int = 84):
    """Elementwise log1p on cash + price block. Pure function; train==inference.

    Robust to dimension drift: only transforms indices that exist. Negative
    values (shouldn't occur in cash/price) are clamped at 0 before log1p.
    """
    o = np.asarray(obs, dtype=np.float64).reshape(-1).copy()
    n = o.shape[0]
    # cash
    if n >= 1:
        o[0] = np.log1p(max(o[0], 0.0))
    # price block = indices 1 .. stock_dim
    hi = min(1 + stock_dim, n)
    if hi > 1:
        block = o[1:hi]
        o[1:hi] = np.log1p(np.clip(block, 0.0, None))
    return o.astype(np.float32)


if _HAS_GYM:

    class StationaryObsWrapper(gym.ObservationWrapper):
        """Apply stationary_transform to every observation during training."""

        def __init__(self, env, stock_dim: int = 84):
            super().__init__(env)
            self.stock_dim = int(stock_dim)

        def observation(self, observation):
            return stationary_transform(observation, self.stock_dim)
