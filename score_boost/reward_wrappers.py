"""
Training-only reward-shaping wrappers for the official FinRL StockTradingEnv.

These wrappers modify ONLY the reward signal seen during training. They never
change observations, actions, or environment dynamics, so a policy trained with
them runs unchanged under the grader's plain `test.py` / `env_stocktrading.py`.

Two evidence-backed techniques (see score_boost/RESEARCH_NOTES.md):

1. RegimeDownsideWrapper  -- "enlarge negative returns when volatility is high"
   (Nik-Elena, FinRL 2023, best Sharpe / -0.40% drawdown). Uses the per-day
   turbulence/vix columns (available in the dataframe at TRAIN time, even though
   they are NOT in the 505-dim observation) to scale up losses in turbulent
   regimes. The agent learns to be defensive when the *observable* price/indicator
   patterns correlate with those regimes.

2. DifferentialSharpeWrapper -- online risk-adjusted reward (Moody & Saffell).
   Replaces raw P&L with the differential Sharpe ratio so the policy directly
   optimizes a risk-adjusted objective.

Both are gymnasium.Wrappers around the unmodified official env.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym


def build_day_volatility(df, risk_col="turbulence", vix_col="vix"):
    """Return a dict: day_index -> volatility in [0, 1] (rank-normalized).

    Robust to outliers via rank normalization. Uses turbulence if present, else
    vix. The df is indexed by the integer 'day' used by the env.
    """
    col = risk_col if risk_col in df.columns else (vix_col if vix_col in df.columns else None)
    if col is None:
        return {}
    # One value per day (turbulence/vix are identical across tickers on a day).
    per_day = df.groupby(level=0)[col].first()
    ranks = per_day.rank(method="average", pct=True)  # in (0, 1]
    return {int(d): float(v) for d, v in ranks.items()}


class RegimeDownsideWrapper(gym.Wrapper):
    """Amplify negative rewards in high-volatility regimes.

    shaped = r * (1 + alpha * vol)          if r < 0
    shaped = r * (1 + gain_bonus * (1-vol)) if r > 0   (optional mild upside tilt)

    where vol in [0,1] is the rank-normalized turbulence/vix of the *current* day.
    alpha>0 makes losses during turbulent periods hurt more, pushing the policy
    toward capital preservation exactly when it matters (improves Sharpe, max
    drawdown, and the Rachev left tail).
    """

    def __init__(self, env, day_vol: dict, alpha: float = 1.0, gain_bonus: float = 0.0):
        super().__init__(env)
        self.day_vol = day_vol
        self.alpha = float(alpha)
        self.gain_bonus = float(gain_bonus)

    def _vol_now(self) -> float:
        # After env.step, env.day is the day whose prices realized this reward.
        day = int(getattr(self.env, "day", 0))
        return self.day_vol.get(day, 0.5)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        vol = self._vol_now()
        r = float(reward)
        if r < 0:
            r = r * (1.0 + self.alpha * vol)
        elif r > 0 and self.gain_bonus > 0:
            r = r * (1.0 + self.gain_bonus * (1.0 - vol))
        return obs, r, terminated, truncated, info


class RandomStartWrapper(gym.Wrapper):
    """Start each training episode at a random day instead of always day 0.

    The official env replays one fixed trajectory from day 0, so every episode
    sees the identical (date, portfolio-state) pairing — a recipe for sequence
    memorization. Randomizing the start day exposes the policy to many more
    (market-state, fresh-portfolio) contexts, a standard anti-overfitting
    technique. Training-only: the grader's env still starts at day 0 and the
    policy is stateless w.r.t. the start day.

    Must wrap the BASE StockTradingEnv directly (uses its internals via
    ``unwrapped``). ``min_remaining`` guarantees episodes keep a meaningful
    horizon (default ~6 months).
    """

    def __init__(self, env, min_remaining: int = 126):
        super().__init__(env)
        self.min_remaining = int(min_remaining)
        self._rng = np.random.default_rng()  # OS-entropy: differs per worker

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        e = self.env.unwrapped
        n_days = len(e.df.index.unique())
        max_start = n_days - self.min_remaining
        if max_start > 1:
            k = int(self._rng.integers(0, max_start))
            if k > 0:
                # Re-seat the freshly reset episode at day k (fresh portfolio).
                e.day = k
                e.data = e.df.loc[k, :]
                e.state = e._initiate_state()
                e.asset_memory = [
                    e.initial_amount
                    + float(np.sum(np.array(e.num_stock_shares)
                                   * np.array(e.state[1:1 + e.stock_dim])))
                ]
                e.date_memory = [e._get_date()]
                e.rewards_memory = []
                e.actions_memory = []
                e.turbulence = 0
                e.cost = 0
                e.trades = 0
                e.terminal = False
                obs = e.state
        return obs, info


class DifferentialSharpeWrapper(gym.Wrapper):
    """Online differential Sharpe ratio reward (Moody & Saffell, 1998).

    Maintains EMAs of the first/second moments of per-step portfolio returns and
    emits the marginal change in the Sharpe ratio as the reward. Directly targets
    risk-adjusted performance rather than raw P&L.
    """

    def __init__(self, env, eta: float = 0.01, scale: float = 100.0):
        super().__init__(env)
        self.eta = float(eta)
        self.scale = float(scale)
        self.A = 0.0  # EMA of returns
        self.B = 0.0  # EMA of squared returns
        self._prev_asset = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.A = 0.0
        self.B = 0.0
        # asset_memory[0] is the initial total asset
        am = getattr(self.env, "asset_memory", None)
        self._prev_asset = float(am[-1]) if am else None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        am = getattr(self.env, "asset_memory", None)
        cur = float(am[-1]) if am else None
        if cur is not None and self._prev_asset and self._prev_asset > 0:
            r = cur / self._prev_asset - 1.0
        else:
            r = 0.0
        self._prev_asset = cur

        dA = r - self.A
        dB = r * r - self.B
        var = self.B - self.A * self.A
        if var > 1e-12:
            dsr = (self.B * dA - 0.5 * self.A * dB) / (var ** 1.5)
        else:
            dsr = r  # warm-up: fall back to raw return
        # update EMAs
        self.A += self.eta * dA
        self.B += self.eta * dB
        return obs, float(dsr) * self.scale, terminated, truncated, info
