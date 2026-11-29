import pickle,numpy as np,pandas as pd
t=pd.read_csv('data/trials.csv')
R=pickle.load(open('results/wp3_raw.pkl','rb'))+pickle.load(open('results/wp3_ext_raw.pkl','rb'))
R=[r for r in R if r['split'].startswith('scaffold')]
rng=np.random.default_rng(0);rows=[]
for r in R:
    s=t.iloc[r['idx']].assign(p=r['p'])
    for m,g in s.groupby('mol_idx'):
        if g.y.sum()==0: continue
        y=g.sort_values('p',ascending=False).y.values
        rand=np.mean([np.argmax(rng.permutation(g.y.values))+1 for _ in range(50)])
        rows.append(dict(split=r['split'],model=r['model'],feat=r['feat'],first=np.argmax(y)+1,rand=rand,hit3=y[:3].max(),n=len(y)))
d=pd.DataFrame(rows)
s=d.groupby(['model','feat']).agg(trials_to_first=('first','mean'),random=('rand','mean'),hit_at_3=('hit3','mean'),n=('first','size')).reset_index()
s['saving_pct']=100*(1-s.trials_to_first/s.random)
print(s.sort_values('trials_to_first').to_string());s.to_csv('results/experiment_savings.csv',index=False)
