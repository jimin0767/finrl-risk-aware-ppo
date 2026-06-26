# Research: Path from 3rd → 1st Place (FinRL Contest, plain test.py)

Date: 2026-06 (week we placed 3rd). Goal: identify highest-expected-value upgrades
*before* building. This file is the decision record.

## Hard constraints (locked with the user)
- **Grader = professor's own copy of the unmodified `test.py`** + **hidden dates**.
  - Plain `env_stocktrading.py`, state = `1 + 2*84 + 4*84 = 505`. No date/ticker identity in obs.
  - **⇒ LLM sentiment/risk signals are UNUSABLE at inference** (agent can't look them up).
    The whole FinRL-DeepSeek apparatus is irrelevant to *our* grading. Confirmed dead end.
- **Score = 20 + 80*(N-Rank)/(N-1).** Rank is what matters; metric not disclosed.
  - `test.py` emits only: cumulative_return, sharpe, max_drawdown, final_portfolio_value.
  - **Winning meta-strategy: be top-tier on ALL of them simultaneously** so we win regardless
    of which the professor ranks on.
- Effort budget: **go big** (long training, sweeps, ensembles, reward shaping all in scope).

## What the literature + past FinRL winners actually did
(Sources: FinRL Contests benchmarking paper arXiv:2504.02281; ICAIF ensemble paper
arXiv:2501.10709; multi-reward RA-DRL Springer 2025; FinRL-DeepSeek arXiv:2502.07393.)

| Team / source | Key technique | Result |
|---|---|---|
| **Nik-Elena** (2023, best Sharpe 9.56) | **risk-aware reward shaping** (enlarge negative returns when volatility high) + extra indicators | max DD **−0.40%** |
| SZU-FIN-621 (2023, best return) | **PPO-Switch ensemble** + action sparsification | highest cum return |
| Otago Alpha (2025, best Sharpe 1.08) | PPO + balanced risk mgmt + extra features | best all-around, DD −28% |
| Ruijian&Sally (2025, +335% return) | GRPO + LLM sentiment reward | DD **−50%** (too risky) |
| ICAIF ensemble study | weighted avg of agent actions | return-vol cut **~50%** |
| RA-DRL (academic) | multi-reward: log-return + **Differential Sharpe** + **drawdown** | better Sharpe & DD together |

Cross-cutting lessons:
1. **Ensembles reduce variance** (~half) → better Sharpe/Rachev. We already confirmed this on
   our 2019-2023 holdout (2-model beat all singles).
2. **Risk-aware reward shaping** is the most-cited drawdown reducer and is **fully legal for us**
   — it lives in our *training* env wrapper, never touches the grader's env.
3. Balanced risk-adjusted performance, not max return, tops a multi-metric leaderboard.

## Our current champion's diagnosed weakness (the 3rd→1st gap)
Full metric suite, current 2-model ensemble, on the true 2019-2023 holdout:

| Metric | Full 2019-23 | 2022 bear |
|---|---|---|
| Cumulative return | +209% | −16.7% |
| Sharpe | 1.01 | −0.48 |
| Sortino | 1.32 | −0.74 |
| **Max drawdown** | **−37.7%** | −30.2% |
| Calmar (ret/MDD) | 5.55 | — |
| **Rachev (5%)** | **0.94** | 0.93 |
| Win rate | 55.8% | 45.6% |

**Diagnosis: the strategy has a FAT LEFT TAIL.**
- Rachev 0.94 < 1.0 ⇒ worst-5% days exceed best-5% days in magnitude. The official contest
  ranks on Rachev; this is the clearest deficiency.
- Return engine is excellent (Calmar 5.55). **The entire gap is downside/tail control.**
- Concretely: 2022 (−17%) and the −38% max drawdown are what a 1st-place model must fix
  *while keeping* the return.

## Ranked action plan (highest expected value first)
1. **Risk-aware reward shaping** in the training wrapper (Nik-Elena's proven idea):
   penalize negative returns more when recent volatility/turbulence is high; optionally add a
   drawdown penalty term. Targets Sharpe + max DD + Rachev at once. Legal (training-only).
2. **Differential Sharpe Ratio (DSR) reward** (academic multi-reward): online risk-adjusted
   reward instead of raw P&L. Directly optimizes the likely ranking metric.
3. **Smarter ensemble**: add a genuinely *defensive* member (trained with #1/#2) to the
   existing runA+full64_s7 blend so the consensus de-risks in downturns. Ensembling already
   proven to help on our holdout; diversity (not count) is what matters.
4. **Regime-aware reward shaping using vix/turbulence (TRAINING ONLY).** IMPORTANT CORRECTION:
   vix/turbulence are in the dataframe but **NOT in the 505-dim obs**, and the grader sets
   `turbulence_threshold=None` (no auto-liquidation at eval). So the agent CANNOT see volatility
   at grade time and we cannot gate exposure at inference. Instead, the training wrapper (which
   has the full df) shapes rewards by regime; the policy learns to act defensively when the
   *observable* price/indicator patterns correlate with high-vol regimes. Defensiveness must be
   baked into the weights, not applied as a runtime rule.
5. **Selection metric upgrade**: pick checkpoints by a blended score (Calmar or Sharpe − λ·|DD|)
   instead of raw cumulative return, evaluated on the 2019-2023 holdout.
6. **Longer training / more seeds**: lower marginal value (we hit a generalization ceiling at
   500k for the [64,64] net), but cheap insurance and feeds the ensemble.

## What we explicitly will NOT do (and why)
- LLM sentiment/risk features — grader's plain env can't supply them at inference.
- Bigger networks — [256,256] overfit badly (proved earlier: +6% vs +72% OOS).
- Changing test.py / the official env — against the rules.
- Exotic algos (SAC/TD3/Transformer) as a *first* move — higher overfit risk on a single
  price trajectory; PPO+shaping is the evidence-backed, lower-risk lever.

## Key implementation note (verified)
- 505-dim obs = [cash, 84 prices, 84 shares, macd×84, rsi_30×84, cci_30×84, dx_30×84]. NO vix,
  NO turbulence in the obs. Grader's `turbulence_threshold=None`.
- vix & turbulence ARE columns in the dataframe ⇒ usable by the **training-time reward wrapper**
  but not by the policy at inference. So we shape rewards by regime during training and let the
  policy learn the correlation to observable features. Checkpoint selection uses the 2019-2023
  holdout via `eval_oos.py` / `analyze_metrics.py` (full metric suite incl. Rachev/Calmar).
- Any reward shaping is training-only and never modifies the official env / test.py.
