"""WP3: T1 molecule x solvent trial outcome. Joint model with solvent descriptors; grouped splits; leave-solvent-out; solvent ranking."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem import Descriptors
import time
mol=pd.read_csv(f'{B}/data/molecules.csv'); T=pd.read_csv(f'{B}/data/trials.csv')
sv=pd.read_csv(f'{B}/data/solvents.csv').set_index('solvent')
sdesc=['dielectric','bp_C','hansen_dD','hansen_dP','hansen_dH','kt_alpha','kt_beta','kt_pistar']
smol={s:Chem.MolFromSmiles(sv.loc[s,'smiles']) for s in sv.index}
for d in ['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors']: sv['rd_'+d]=[getattr(Descriptors,d)(smol[s]) for s in sv.index]
SD=sv.loc[T.solvent,sdesc+[c for c in sv if c.startswith('rd_')]].values
SOH=pd.get_dummies(T.solvent).values.astype(float)
D=pd.read_csv(f'{B}/data/X_rdkit2d.csv').values; Fc=np.load(f'{B}/data/X_morgan_count.npy')
mi=T.mol_idx.values; y=T.y.values
SC=T.sol_class.map({'RS':0,'KS':1,'TS':2,'PS':3}).fillna(-1).values[:,None]
FEATS={'mol+solvdesc':np.c_[D[mi],SD],'mol+onehot':np.c_[D[mi],SOH],'mol+solvdesc+morgan':np.c_[D[mi],SD,Fc[mi]],
       'mol+solvdesc+solclass':np.c_[D[mi],SD,SC],'solvdesc_only':SD,'mol_only':D[mi]}
spl=json.load(open(f'{B}/data/splits.json'))
def fold_vec(sname):
    if sname=='solvent_loso': return pd.factorize(T.solvent,sort=True)[0]
    if sname.startswith('pairrandom'): return np.random.RandomState(int(sname[-1])).permutation(len(T))%5
    return np.array(spl[sname])[mi]
class SolventPrior(BaseEstimator,ClassifierMixin):
    """baseline: per-solvent training success rate (solvent one-hot columns are last 18 of mol+onehot)"""
    def fit(self,X,y): S=X[:,-18:]; self.r_=(S*y[:,None]).sum(0)/np.maximum(S.sum(0),1); self.classes_=np.array([0,1]); return self
    def predict_proba(self,X): p=X[:,-18:]@self.r_; return np.c_[1-p,p]
class PerSolventRF(BaseEstimator,ClassifierMixin):
    """Pillong-style: separate RF per solvent (onehot last 18 cols), molecule descriptors otherwise"""
    def __init__(self,leaf=1,mf='sqrt'): self.leaf=leaf; self.mf=mf
    def fit(self,X,y):
        S=X[:,-18:].argmax(1); self.m_={}
        for s in np.unique(S):
            idx=S==s; self.m_[s]=RandomForestClassifier(300,min_samples_leaf=self.leaf,max_features=self.mf,class_weight='balanced',n_jobs=1,random_state=0).fit(X[idx,:-18],y[idx]) if len(np.unique(y[idx]))>1 else float(y[idx].mean())
        self.classes_=np.array([0,1]); return self
    def predict_proba(self,X):
        S=X[:,-18:].argmax(1); p=np.zeros(len(X))
        for s in np.unique(S):
            idx=S==s; m=self.m_.get(s,0.5); p[idx]=m.predict_proba(X[idx,:-18])[:,1] if hasattr(m,'predict_proba') else m
        return np.c_[1-p,p]
def space(m):
    rng=np.random.RandomState(1); N=10
    if m=='SolventPrior': return (lambda p: SolventPrior()),[{}]
    if m=='PerSolventRF': return (lambda p: PerSolventRF(**p)),[dict(leaf=l,mf=f) for l in [1,3,8] for f in ['sqrt',0.3]]
    if m=='RF': return (lambda p: RandomForestClassifier(300,max_features=p['mf'],min_samples_leaf=p['leaf'],class_weight='balanced_subsample',n_jobs=1,random_state=0)),[dict(mf=mf,leaf=l) for mf in ['sqrt',0.1,0.3] for l in [1,5,15]]
    fac,grid=model_space(m); return fac,grid[:N]
MAIN=[('SolventPrior','mol+onehot'),('PerSolventRF','mol+onehot'),('LogReg','mol+solvdesc'),('RF','mol+solvdesc'),('LightGBM','mol+solvdesc'),('MLP','mol+solvdesc')]
ABL=[('LightGBM','mol+onehot'),('LightGBM','mol+solvdesc+morgan'),('LightGBM','mol+solvdesc+solclass'),('LightGBM','solvdesc_only'),('LightGBM','mol_only')]
jobs=[]
for sname in ([f'scaffold_s{s}' for s in range(5,10)] if 'ext' in sys.argv else [f'scaffold_s{s}' for s in range(5)]+['cluster_loco','pairrandom_0']):
    f=fold_vec(sname)
    for k in np.unique(f):
        for m,fe in MAIN+(ABL if sname.startswith('scaffold') and 'ext' not in sys.argv else []): jobs.append((sname,int(k),m,fe))
f=fold_vec('solvent_loso')
for k in ([] if 'ext' in sys.argv else np.unique(f)):
    for m,fe in [('LogReg','mol+solvdesc'),('RF','mol+solvdesc'),('LightGBM','mol+solvdesc'),('MLP','mol+solvdesc'),('LightGBM','mol_only')]: jobs.append(('solvent_loso',int(k),m,fe))
def run(sname,k,m,fe):
    f=fold_vec(sname); tr,te=np.where(f!=k)[0],np.where(f==k)[0]
    X=FEATS[fe]; fac,grid=space(m)
    g=mol.scaffold.values[mi[tr]] if not sname.startswith('pairrandom') else np.arange(len(tr))
    est,bp,inner=tune_fit(fac,grid,X[tr],y[tr],g,0)
    p=est.predict_proba(X[te])[:,1]
    return dict(split=sname,fold=k,model=m,feat=fe,idx=te.tolist(),p=p.tolist(),thr=float(y[tr].mean()),params=str(bp),inner_auc=inner)
if __name__=='__main__':
    t=time.time(); print(len(jobs),'jobs',flush=True)
    import os, hashlib
    CK=f'{B}/.cache/ck3'; os.makedirs(CK,exist_ok=True)
    def runck(*j):
        fn=f"{CK}/{hashlib.md5(str(j).encode()).hexdigest()}.pkl"
        if os.path.exists(fn): return pd.read_pickle(fn)
        r=run(*j); pd.to_pickle(r,fn); return r
    R=Parallel(n_jobs=4,verbose=5)(delayed(runck)(*j) for j in jobs)
    pd.to_pickle(R,f'{B}/results/'+('wp3_ext_raw.pkl' if 'ext' in sys.argv else 'wp3_raw.pkl')); print('done',time.time()-t)
