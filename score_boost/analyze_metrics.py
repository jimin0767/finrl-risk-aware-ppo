"""Compute the full metric suite (incl. Rachev, Sortino, Calmar, RoMaD) for our
current ensemble on the 2019-2023 holdout, to see where we'd gain rank."""
import sys, os
from pathlib import Path
import numpy as np
STARTER = Path(__file__).resolve().parent.parent / "finrl_competition_starter"
sys.path.insert(0, str(STARTER)); os.chdir(STARTER)
from test import load_market_dataframe, make_official_finrl_env, get_indicators
import importlib.util
def load_agent_from(model_dir):
    sub = Path(model_dir)/"submission.py"
    if not sub.exists(): sub = STARTER/"student_submission"/"submission.py"
    spec=importlib.util.spec_from_file_location("s_"+str(abs(hash(model_dir))), sub)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.load_agent(model_dir)

def metrics(vals):
    vals=np.asarray(vals,float); r=vals[1:]/vals[:-1]-1
    cr=vals[-1]/vals[0]-1
    sharpe=np.sqrt(252)*r.mean()/(r.std()+1e-12)
    downside=r[r<0]; sortino=np.sqrt(252)*r.mean()/(downside.std()+1e-12) if len(downside)>0 else 0
    rm=np.maximum.accumulate(vals); dd=(vals/rm-1); mdd=dd.min()
    calmar=(cr)/(abs(mdd)+1e-12)
    # Rachev ratio: CVaR of gains (top 5%) / CVaR of losses (bottom 5%)
    q=0.05; sr=np.sort(r)
    n=len(sr); k=max(1,int(n*q))
    left=sr[:k].mean(); right=sr[-k:].mean()
    rachev=right/(abs(left)+1e-12)
    return dict(cum_return=cr, sharpe=sharpe, sortino=sortino, max_dd=mdd, calmar=calmar, rachev=rachev,
                win_rate=(r>0).mean(), worst_day=r.min(), best_day=r.max())

def run(agent, dfile, s, e):
    df=load_market_dataframe(split="train",data_file=dfile,local_csv=None,start_date=s,end_date=e)
    env=make_official_finrl_env(df=df); obs,_=env.reset(); done=False
    while not done:
        a=agent.act(obs); obs,_,t,tr,_=env.step(np.asarray(a,dtype=np.float32)); done=bool(t or tr)
    return metrics(env.asset_memory)

ag=load_agent_from(sys.argv[1])
print(f"MODEL: {sys.argv[1]}")
for label,dfile,s,e in [("2019-2023 FULL","trade_data_2019_2023.csv","2019-01-01","2023-12-31"),
                        ("2022 BEAR","trade_data_2019_2023.csv","2022-01-01","2022-12-31")]:
    m=run(ag,dfile,s,e)
    print(f"\n[{label}]")
    for k,v in m.items(): print(f"  {k:12s} {v:+.4f}")
