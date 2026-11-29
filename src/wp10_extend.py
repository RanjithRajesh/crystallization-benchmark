"""Extend 5-seed ablations to all 10 scaffold seeds (T1 LightGBM feature variants; T2 RF/LightGBM/LogReg feature variants)."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import wp3_trials as W3
from common import *
from joblib import Parallel, delayed
mol=pd.read_csv(f'{B}/data/molecules.csv'); y2=mol.T2_label.values
spl=json.load(open(f'{B}/data/splits.json'))
Fc=np.load(f'{B}/data/X_morgan_count.npy'); MA=np.load(f'{B}/data/X_maccs.npy'); D=pd.read_csv(f'{B}/data/X_rdkit2d.csv').values
F2={'rdkit2d':D,'morgan':Fc,'maccs':MA,'rdkit2d+morgan':np.c_[D,Fc]}
def run2(sname,seed,k,m,fe):
    f=np.array(spl[sname]); tr,te=np.where(f!=k)[0],np.where(f==k)[0]
    fac,grid=model_space(m); est,bp,inner=tune_fit(fac,grid,F2[fe][tr],y2[tr],mol.scaffold.values[tr],seed)
    return dict(split=sname,seed=seed,fold=k,model=m,feat=fe,idx=te.tolist(),p=est.predict_proba(F2[fe][te])[:,1].tolist(),thr=float(y2[tr].mean()),params=str(bp),inner_auc=inner,n_train=len(tr))
if __name__=='__main__':
    j1=[(f'scaffold_s{s}',k,m,fe) for s in range(5,10) for k in range(5) for m,fe in W3.ABL]
    j2=[(f'scaffold_s{s}',s,k,m,fe) for s in range(5,10) for k in range(5) for m in ['RF','LightGBM','LogReg'] for fe in ['rdkit2d','morgan','maccs']]
    nj=int(os.environ.get('NJ','4'))
    R1=Parallel(n_jobs=nj,verbose=2)(delayed(W3.run)(*j) for j in j1); pd.to_pickle(R1,f'{B}/results/wp10_T1_abl_ext.pkl')
    R2=Parallel(n_jobs=nj,verbose=2)(delayed(run2)(*j) for j in j2); pd.to_pickle(R2,f'{B}/results/wp10_T2_abl_ext.pkl')
    print('done')
