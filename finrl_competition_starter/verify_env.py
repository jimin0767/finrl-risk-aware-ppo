"""Clean environment + data verification. Writes results to verify_report.json."""
from __future__ import annotations
import json, traceback
report = {}

def safe(name, fn):
    try:
        report[name] = fn()
    except Exception as e:
        report[name] = {"ERROR": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}

def versions():
    import numpy, pandas, gymnasium, stable_baselines3, datasets
    return dict(numpy=numpy.__version__, pandas=pandas.__version__,
               gymnasium=gymnasium.__version__, sb3=stable_baselines3.__version__,
               datasets=datasets.__version__)
safe("versions", versions)

def finrl_indicators():
    import finrl
    from finrl.config import INDICATORS
    return {"finrl_version": getattr(finrl, "__version__", "?"), "INDICATORS": list(INDICATORS)}
safe("finrl", finrl_indicators)

def test_get_indicators():
    import sys
    sys.path.insert(0, ".")
    from test import get_indicators
    return list(get_indicators())
safe("test_get_indicators", test_get_indicators)

def dataset_info():
    from datasets import load_dataset
    import pandas as pd
    ds = load_dataset("benstaf/nasdaq_2013_2023", data_files="train_data_2013_2018.csv", split="train")
    df = pd.DataFrame(ds)
    info = {"columns": list(df.columns), "shape": list(df.shape)}
    if "tic" in df.columns:
        info["n_tickers"] = int(df["tic"].nunique())
        info["sample_tickers"] = sorted(df["tic"].unique())[:10]
    if "date" in df.columns:
        info["date_min"] = str(df["date"].min())
        info["date_max"] = str(df["date"].max())
    if "date" in df.columns and "tic" in df.columns:
        c = df.groupby("date")["tic"].nunique()
        info["balanced"] = bool((c == c.iloc[0]).all())
        info["tics_per_day_min"] = int(c.min())
        info["tics_per_day_max"] = int(c.max())
    return info
safe("dataset", dataset_info)

def build_env_check():
    import sys
    sys.path.insert(0, ".")
    from test import load_market_dataframe, make_official_finrl_env, get_indicators
    df = load_market_dataframe(split="train", data_file="train_data_2013_2018.csv",
                               local_csv=None, start_date="2017-01-01", end_date="2017-03-31")
    env = make_official_finrl_env(df=df)
    obs, _ = env.reset()
    import numpy as np
    obs = np.asarray(obs, dtype=float)
    inds = get_indicators()
    return {
        "stock_dim": int(env.stock_dim),
        "state_space": int(env.state_space),
        "obs_len": int(obs.shape[0]),
        "action_space_shape": list(env.action_space.shape),
        "obs_space_shape": list(env.observation_space.shape),
        "n_indicators_used": len(inds),
        "obs_min": float(np.min(obs)), "obs_max": float(np.max(obs)),
        "obs_first8": [float(x) for x in obs[:8]],
    }
safe("env_check", build_env_check)

with open("verify_report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)
print("VERIFY_DONE")
