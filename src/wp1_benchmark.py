"""WP1: build corrected Pillong benchmark (molecule-level + trial-level), features, and saved splits."""
import pandas as pd, numpy as np, json, os, warnings; warnings.filterwarnings('ignore')
from rdkit import Chem, RDLogger, DataStructs; RDLogger.DisableLog('rdApp.*')
from rdkit.Chem import Descriptors, rdFingerprintGenerator, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold
B=__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
df=pd.read_csv(f'{B}/data/raw/pillong2017_crystallization.csv')
SOLV=[c[2:] for c in df if c.startswith('C-')]
df=df[df[[f'C-{s}' for s in SOLV]].notna().any(axis=1)].reset_index(drop=True)   # drop 14 untested
mols=[Chem.MolFromSmiles(s) for s in df.SMILES]
df['scaffold']=[MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
df['generic_scaffold']=[Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))) for m in mols]
C=[f'C-{s}' for s in SOLV]
pos=df[C].isin(['XX','YX']); n=df[C].notna().sum(1)
df['n_trials']=n; df['n_success']=pos.sum(1); df['success_frac']=df.n_success/n
df['T2_label']=(df.success_frac>=df.success_frac.median()).astype(int)
df['any_success']=pos.any(axis=1).astype(int)
df['purity_ok']=(df.Purity>=99).astype(int)
mol=df[['PID','SMILES','Cluster','scaffold','generic_scaffold','Purity','purity_ok','n_trials','n_success','success_frac','T2_label','any_success']]
mol.to_csv(f'{B}/data/molecules.csv',index=False)
rank={'XX':5,'YX':4,'CT':3,'FI':2,'DR':1,'AM':0}
rows=[]
for i,r in df.iterrows():
    for s in SOLV:
        c=r[f'C-{s}']
        if isinstance(c,str):
            rows.append(dict(mol_idx=i,PID=r.PID,solvent=s,outcome=c,y=int(c in('XX','YX')),ordinal=rank[c],sol_class=r[f'S-{s}']))
pd.DataFrame(rows).to_csv(f'{B}/data/trials.csv',index=False)
# features
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
np.save(f'{B}/data/X_morgan_count.npy',np.array([gen.GetCountFingerprintAsNumPy(m) for m in mols]))
np.save(f'{B}/data/X_morgan_bit.npy',np.array([gen.GetFingerprintAsNumPy(m) for m in mols]))
np.save(f'{B}/data/X_maccs.npy',np.array([np.array(list(MACCSkeys.GenMACCSKeys(m))) for m in mols]))
D=pd.DataFrame([{k:f(m) for k,f in Descriptors.descList} for m in mols]).replace([np.inf,-np.inf],np.nan)
D=D.loc[:,D.std()>0]; D.to_csv(f'{B}/data/X_rdkit2d.csv',index=False)
# splits
fps=[gen.GetFingerprint(m) for m in mols]
def stats(tr,te):
    sim=[max(DataStructs.BulkTanimotoSimilarity(fps[j],[fps[k] for k in tr])) for j in te]
    return dict(n_train=len(tr),n_test=len(te),scaf_train=int(df.scaffold.iloc[tr].nunique()),scaf_test=int(df.scaffold.iloc[te].nunique()),
                pos_train=float(df.T2_label.iloc[tr].mean()),pos_test=float(df.T2_label.iloc[te].mean()),
                trial_pos_test=float(df.n_success.iloc[te].sum()/df.n_trials.iloc[te].sum()),
                nn_tanimoto_test_median=float(np.median(sim)))
splits={}; allstats=[]
def group_kfold(groups,seed,k=5):
    # balanced greedy assignment of shuffled groups to folds (by molecule count)
    rng=np.random.RandomState(seed); ug=pd.Series(groups).value_counts()
    order=rng.permutation(ug.index); size=np.zeros(k); fold_of={}
    # big groups first (random tie order) to keep folds balanced
    order=sorted(order,key=lambda g:-ug[g]+rng.rand()*0.5)
    for g in order: f=int(np.argmin(size)); fold_of[g]=f; size[f]+=ug[g]
    return np.array([fold_of[g] for g in groups])
for scheme,groups in [('scaffold',df.scaffold.values),('random',np.arange(len(df)))]:
    for seed in range(10):
        f=group_kfold(groups,seed) if scheme=='scaffold' else np.random.RandomState(seed).permutation(len(df))%5
        splits[f'{scheme}_s{seed}']=f.tolist()
        for k in range(5):
            tr,te=np.where(f!=k)[0],np.where(f==k)[0]; st=stats(tr,te); st.update(scheme=scheme,seed=seed,fold=k); allstats.append(st)
cl=df.Cluster.values; splits['cluster_loco']=(pd.factorize(cl,sort=True)[0]).tolist()
for k in np.unique(splits['cluster_loco']):
    f=np.array(splits['cluster_loco']); tr,te=np.where(f!=k)[0],np.where(f==k)[0]; st=stats(tr,te); st.update(scheme='cluster',seed=0,fold=int(k)); allstats.append(st)
json.dump(splits,open(f'{B}/data/splits.json','w'))
S=pd.DataFrame(allstats); S.to_csv(f'{B}/results/split_statistics.csv',index=False)
print('molecules',len(df),'trials',len(rows),'trial pos',np.mean([r['y'] for r in rows]).round(3))
print('scaffolds',df.scaffold.nunique(),'generic',df.generic_scaffold.nunique(),'clusters',df.Cluster.nunique())
print(S.groupby('scheme')[['n_test','scaf_test','pos_test','nn_tanimoto_test_median']].agg(['mean','min','max']).round(3).T)
