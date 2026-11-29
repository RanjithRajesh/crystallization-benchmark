"""WP2: T2 molecule-level crystallization propensity (success fraction >= median). Nested grouped CV."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
from joblib import Parallel, delayed
import time, itertools
mol=pd.read_csv(f'{B}/data/molecules.csv'); y=mol.T2_label.values
spl=json.load(open(f'{B}/data/splits.json'))
Fb=np.load(f'{B}/data/X_morgan_bit.npy'); Fc=np.load(f'{B}/data/X_morgan_count.npy'); MA=np.load(f'{B}/data/X_maccs.npy')
D=pd.read_csv(f'{B}/data/X_rdkit2d.csv').values
FEATS={'rdkit2d':D,'morgan':Fc,'maccs':MA,'rdkit2d+morgan':np.c_[D,Fc],'morgan_bit':Fb}
MAIN={'Dummy':'rdkit2d','kNN-Tanimoto':'morgan_bit','SVM-Tanimoto':'morgan_bit','LogReg':'rdkit2d+morgan','RF':'rdkit2d+morgan','LightGBM':'rdkit2d+morgan','MLP':'rdkit2d+morgan'}
ABL={m:['rdkit2d','morgan','maccs','rdkit2d+morgan'] for m in ['RF','LightGBM','LogReg']}
jobs=[]
schemes=[(f'scaffold_s{s}',s) for s in range(10)]+[('cluster_loco',0)]+[(f'random_s{s}',s) for s in range(3)]
for sname,seed in schemes:
    f=np.array(spl[sname])
    for k in np.unique(f):
        for m,fe in MAIN.items(): jobs.append((sname,seed,int(k),m,fe))
        if sname in ('scaffold_s0','scaffold_s1','scaffold_s2','scaffold_s3','scaffold_s4'):
            for m,fl in ABL.items():
                for fe in fl:
                    if fe!=MAIN[m]: jobs.append((sname,seed,int(k),m,fe))
def run(sname,seed,k,m,fe):
    f=np.array(spl[sname]); tr,te=np.where(f!=k)[0],np.where(f==k)[0]
    X=FEATS[fe]; fac,grid=model_space(m)
    g=mol.scaffold.values[tr] if not sname.startswith('random') else np.arange(len(tr))
    est,bp,inner=tune_fit(fac,grid,X[tr],y[tr],g,seed)
    p=est.predict_proba(X[te])[:,1]
    return dict(split=sname,seed=seed,fold=k,model=m,feat=fe,idx=te.tolist(),p=p.tolist(),thr=float(y[tr].mean()),params=str(bp),inner_auc=inner,n_train=len(tr))
t=time.time(); print(len(jobs),'jobs',flush=True)
R=Parallel(n_jobs=4,verbose=5)(delayed(run)(*j) for j in jobs)
pd.to_pickle(R,f'{B}/results/wp2_raw.pkl'); print('done',time.time()-t)
