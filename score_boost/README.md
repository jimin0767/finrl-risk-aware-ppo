# Score-Boost Experiments (isolated from the verified submission)

This folder explores improvements **without touching** `../finrl_competition_starter/`.
The original verified single-model submission there remains a safe fallback.

## Key idea: validate on TRUE unseen data
The HuggingFace dataset `benstaf/nasdaq_2013_2023` also contains
`trade_data_2019_2023.csv` — 5 years (2019–2023) the models never trained on.
`eval_oos.py` scores any model on this holdout using the **official, unmodified**
`test.py` machinery (it `chdir`s into the starter folder and reuses its env +
metrics). This is the strongest available proxy for the hidden grading period.

Run (model_dir must be an ABSOLUTE path):
```
../finrl_competition_starter/.venv/Scripts/python.exe eval_oos.py --model_dir "<ABS_PATH_TO_MODEL_DIR>"
```

## Result: a 2-model ensemble beats every single model

Action-averaging ensemble of two **decorrelated** PPO policies:
- `runA`      — trained 2013–2017H1, generalization/risk-control focused
- `full64_s7` — trained on full 2013–2018, return focused
- weights 0.6 / 0.4 (slight tilt to runA for bear-market protection)

Performance on the 2019–2023 holdout (per-year mean / Sharpe / worst year):

| Model                         | OOS yr mean | OOS Sharpe | Worst yr (2022) | 5yr total |
|-------------------------------|-------------|------------|-----------------|-----------|
| full64 (original submission)  | +21.0%      | 0.97       | −36.8%          | +178%     |
| full64_s7 (solo)              | +26.8%      | 1.16       | −22.1%          | +185%     |
| runA (solo)                   | +22.0%      | 1.25       | −11.0%          | +151%     |
| 3-member equal ensemble       | +22.2%      | 0.96       | −39.3%          | +156%     |
| longer-trained full64 (950k)  | +28.3%      | 1.17       | −25.9%          | +134%     |
| **2-member runA+s7 (0.6/0.4)**| **+31.8%**  | **1.42**   | **−16.7%**      | **+209%** |

Lesson: *decorrelated* members help; piling on correlated full-range models
(or just training longer) does not break the [64,64] generalization ceiling.

## The final candidate
`final_ensemble_submission/` — self-contained:
```
submission.py            # ensemble loader (averages members' actions)
ensemble.json            # member weights
members/runA/            # saved_agent.zip + obs_norm.npz + config.json
members/full64_s7/       # saved_agent.zip + obs_norm.npz + config.json
```
Verified crash-free under the real `test.py` on multiple windows (incl. the
Q4-2018 bear quarter). To submit this instead of the single model, copy its
contents into `student_submission/` (see the chat summary for the exact steps).
```
