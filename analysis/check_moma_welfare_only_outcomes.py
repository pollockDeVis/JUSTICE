"""Table S5: median 2100 warming and abatement spending of the welfare-only outcome in each experiment, 1,001 members.

Run:    python analysis/check_moma_welfare_only_outcomes.py
Output: data/moma_paper/input/single_region/welfare_only_outcomes_1001.csv
"""
import os,sys; os.environ['OMP_NUM_THREADS']='1'; sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; D=str(ROOT/'data/moma_paper/input')+'/'; OUT=D+'single_region/welfare_only_outcomes_1001.csv'
os.chdir(ROOT); sys.path.insert(0,str(ROOT))
import warnings; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd
from multiprocessing import Pool
B={'baseline':'CAAAA','income_groups':'DBAAA','zero_discounting_all':'ADBAA','survey_discounting':'BBDBB','demographic_discounting':'AAEAA','zero_discounting_developing':'DBDDD','income_groups_regional_discounting':'AAAAC'}
def f(a):
    from justice.util.pareto_nash_simulate import NashProfileSimulator, build_policy_bank_from_5row_csv
    e,m=a; b,c=build_policy_bank_from_5row_csv(D+e+'/03_reference/candidates.csv',D+e+'/config.json',n_agents=5); c['climate_ensemble_members']=[int(x) for x in m]
    s=NashProfileSimulator(b,c,mapping_base_path='data/input'); o,d=s.simulate(tuple('ABCDE'.index(x) for x in B[e])); g=np.asarray(s.region_to_macro)
    q=lambda k:np.array([d[k][g==i][:,10:86].sum((0,1)) for i in range(5)])
    return e,np.asarray(d['global_temperature'])[85],q('abatement_cost'),q('gross_economic_output')
if __name__=='__main__':
    T=[(e,m) for e in B for m in np.array_split(np.arange(1,1002),13)]; R={}
    with Pool(3,maxtasksperchild=1) as p:  # the model caches its climate members, so one process per batch
        for e,t,A,Y in p.imap(f,T,chunksize=1): R.setdefault(e,[]).append((t,A,Y))
    rows=[]
    for e,v in R.items():
        t=np.concatenate([x[0] for x in v]); A=np.concatenate([x[1] for x in v],1); Y=np.concatenate([x[2] for x in v],1)
        rows.append([e,B[e],np.median(t),100*(t>2).mean(),*(100*A/Y).mean(1),100*(A.sum(0)/Y.sum(0)).mean(),100*(A[3:].sum(0)/A.sum(0)).mean()])
    pd.DataFrame(rows,columns=['experiment','policies','median_T2100','share_above_2C']+[f'spend_{i}' for i in range(5)]+['world_spend','richer_share']).to_csv(OUT,index=False,float_format='%.6g'); print('DONE')
