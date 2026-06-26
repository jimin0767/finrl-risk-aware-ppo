"""Evaluate a trained candidate across multiple market periods.

Mirrors the official evaluator (same data loader, env kwargs, metrics) but pins
the indicator list once so every period is scored consistently. Usage:

    ./.venv/Scripts/python.exe eval_candidate.py --model_dir candidates/runA
"""
from __future__ import annotations
import argparse, sys, statistics
import numpy as np

sys.path.insert(0, ".")
from test import load_market_dataframe, compute_metrics, get_indicators
from student_submission.train_agent import make_env_fixed
import student_submission.submission as submission

# Cold, single call -> matches the grader's 4-indicator / 505-dim state.
INDICATORS = list(get_indicators())

# (label, start, end, is_out_of_sample_for_2013-2017H1-trained-models)
PERIODS = [
    ("2014",        "2014-01-01", "2014-12-31", False),
    ("2015",        "2015-01-01", "2015-12-31", False),
    ("2016",        "2016-01-01", "2016-12-31", False),
    ("2017",        "2017-01-01", "2017-12-31", False),
    ("2017H2",      "2017-07-01", "2017-12-31", True),
    ("2018",        "2018-01-01", "2018-12-31", True),
    ("2017H2-2018", "2017-07-01", "2018-12-31", True),
    ("2017-2018",   "2017-01-01", "2018-12-31", True),
]


def run_period(agent, start, end):
    df = load_market_dataframe(split="train", data_file="train_data_2013_2018.csv",
                               local_csv=None, start_date=start, end_date=end)
    env = make_env_fixed(df, INDICATORS)
    obs, _ = env.reset()
    done = False
    while not done:
        action = agent.act(obs)
        obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
        done = bool(terminated or truncated)
    return compute_metrics(env.asset_memory)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    args = ap.parse_args()

    agent = submission.load_agent(args.model_dir)
    print(f"=== {args.model_dir}  (agent={type(agent).__name__}, indicators={len(INDICATORS)}) ===")
    oos_rets, oos_sharpes = [], []
    for label, s, e, is_oos in PERIODS:
        m = run_period(agent, s, e)
        tag = "OOS" if is_oos else "in "
        print(f"[{tag}] {label:<12} ret={m['cumulative_return']:+.4f} "
              f"sharpe={m['sharpe']:+.3f} maxDD={m['max_drawdown']:+.3f} "
              f"final=${m['final_portfolio_value']:,.0f}")
        if is_oos:
            oos_rets.append(m["cumulative_return"])
            oos_sharpes.append(m["sharpe"])
    print(f"--- OOS mean return={statistics.mean(oos_rets):+.4f} "
          f"min={min(oos_rets):+.4f} mean sharpe={statistics.mean(oos_sharpes):+.3f}")


if __name__ == "__main__":
    main()
