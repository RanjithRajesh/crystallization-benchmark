"""Experiment-saving simulation: trials to first success when solvents are tried in model-ranked order (scaffold splits, 10 seeds).
Includes two non-ML baselines computed per training fold: solvent prior, and solvent x solubility-class prior."""
import os,pickle,numpy as np,pandas as pd,json
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t=pd.read_csv(f'{B}/data/trials.csv'); spl=json.load(open(f'{B}/data/splits.json'))
R=[]
for f in ['wp3_raw.pkl','wp3_ext_raw.pkl','wp10_T1_abl_ext.pkl']:
    if os.path.exists(f'{B}/results/{f}'): R+=pickle.load(open(f'{B}/results/{f}','rb'))
R=[r for r in R if r['split'].startswith('scaffold')]
# non-ML baselines per split/fold
for s in range(10):
    fv=np.array(spl[f'scaffold_s{s}'])[t.mol_idx.values]
    for k in range(5):
        tr,te=np.where(fv!=k)[0],np.where(fv==k)[0]; T=t.iloc[tr]
        ps=T.groupby('solvent').y.mean(); pc=T.groupby(['solvent','sol_class']).y.mean()
        p1=t.iloc[te].solvent.map(ps).values
        p2=np.array([pc.get((a,b),ps[a]) for a,b in zip(t.iloc[te].solvent,t.iloc[te].sol_class)])
        R.append(dict(split=f'scaffold_s{s}',fold=k,model='NoML-solvent',feat='solvent prior',idx=te.tolist(),p=p1.tolist()))
        R.append(dict(split=f'scaffold_s{s}',fold=k,model='NoML-solvent+solclass',feat='solvent x solubility-class prior',idx=te.tolist(),p=p2.tolist()))
rng=np.random.default_rng(0); rows=[]
for r in R:
    s=t.iloc[r['idx']].assign(p=np.array(r['p'])+rng.uniform(0,1e-9,len(r['idx'])))
    for m,g in s.groupby('mol_idx'):
        if g.y.sum()==0: continue
        y=g.sort_values('p',ascending=False).y.values
        rand=np.mean([np.argmax(rng.permutation(g.y.values))+1 for _ in range(50)])
        rows.append(dict(split=r['split'],model=r['model'],feat=r['feat'],first=np.argmax(y)+1,rand=rand,hit3=y[:3].max()))
d=pd.DataFrame(rows)
s=d.groupby(['model','feat']).agg(trials_to_first=('first','mean'),random=('rand','mean'),hit_at_3=('hit3','mean'),n_seeds=('split','nunique'),n=('first','size')).reset_index()
s['saving_pct']=100*(1-s.trials_to_first/s.random)
# per-seed spread
ps=d.groupby(['model','feat','split']).agg(f=('first','mean'),r=('rand','mean')); ps['sav']=100*(1-ps.f/ps.r)
s=s.merge(ps.groupby(['model','feat']).sav.std().rename('saving_sd_over_seeds').reset_index())
print(s.sort_values('trials_to_first').round(3).to_string()); s.to_csv(f'{B}/results/experiment_savings.csv',index=False)
