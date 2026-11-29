"""Within-molecule solvent-ranking AUC (mean over molecules with both outcomes) vs overall trial AUC, scaffold splits, 10 seeds."""
import os,pickle,numpy as np,pandas as pd,json
from sklearn.metrics import roc_auc_score
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t=pd.read_csv(f'{B}/data/trials.csv');y=t.y.values;spl=json.load(open(f'{B}/data/splits.json'))
R=[]
for f in ['wp3_raw.pkl','wp3_ext_raw.pkl','wp10_T1_abl_ext.pkl']: R+=pickle.load(open(f'{B}/results/{f}','rb'))
R=[r for r in R if r['split'].startswith('scaffold')]
for s in range(10):
    fv=np.array(spl[f'scaffold_s{s}'])[t.mol_idx.values]
    for k in range(5):
        tr,te=np.where(fv!=k)[0],np.where(fv==k)[0];T=t.iloc[tr];ps=T.groupby('solvent').y.mean();pc=T.groupby(['solvent','sol_class']).y.mean()
        R.append(dict(split=f'scaffold_s{s}',fold=k,model='No ML',feat='solvent prior',idx=te.tolist(),p=t.iloc[te].solvent.map(ps).values.tolist()))
        R.append(dict(split=f'scaffold_s{s}',fold=k,model='No ML',feat='solvent x solubility-class prior',idx=te.tolist(),p=[pc.get((a,b),ps[a]) for a,b in zip(t.iloc[te].solvent,t.iloc[te].sol_class)]))
rows=[]
for r in R:
    s=t.iloc[r['idx']].assign(p=r['p']); w=[]
    for m,g in s.groupby('mol_idx'):
        if 0<g.y.sum()<len(g): w.append(roc_auc_score(g.y,g.p))
    mp=s.groupby('mol_idx').agg(y=('y','mean'),p=('p','mean'))
    rows.append(dict(split=r['split'],model=r['model'],feat=r['feat'],auc_trial=roc_auc_score(s.y,s.p),auc_within_molecule=np.mean(w)))
d=pd.DataFrame(rows).groupby(['split','model','feat']).mean().reset_index()
out=d.groupby(['model','feat'])[['auc_trial','auc_within_molecule']].agg(['mean','std']).round(3)
print(out.sort_values(('auc_within_molecule','mean'),ascending=False).to_string()); out.to_csv(f'{B}/results/T1_within_molecule.csv')
