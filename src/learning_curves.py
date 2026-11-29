"""Learning curves for T2 and T1 (scaffold splits, training scaffolds subsampled)."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
from joblib import Parallel, delayed

# ---------------- learning curves (fixed, mid-grid hyperparameters; scaffold splits; training scaffolds subsampled) -------------
def lc_job(task,seed,k,frac,model,rep):
    mol=pd.read_csv(f'{B}/data/molecules.csv'); D=pd.read_csv(f'{B}/data/X_rdkit2d.csv').values
    spl=json.load(open(f'{B}/data/splits.json')); f=np.array(spl[f'scaffold_s{seed}'])
    trm,tem=np.where(f!=k)[0],np.where(f==k)[0]
    rng=np.random.RandomState(rep*100+seed); sc=np.unique(mol.scaffold.values[trm]); keep=set(rng.permutation(sc)[:max(2,int(round(frac*len(sc))))])
    trm=trm[[s in keep for s in mol.scaffold.values[trm]]]
    mk={'LightGBM':lambda: lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=8,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,class_weight='balanced',verbose=-1,n_jobs=1,random_state=0),
        'RF':lambda: RandomForestClassifier(300,max_features=0.3,min_samples_leaf=3,class_weight='balanced_subsample',n_jobs=1,random_state=0),
        'LogReg':lambda: make_pipeline(*prep(),LogisticRegression(C=0.1,max_iter=2000,class_weight='balanced'))}[model]
    if task=='T2':
        y=mol.T2_label.values
        if len(np.unique(y[trm]))<2: return None
        p=mk().fit(D[trm],y[trm]).predict_proba(D[tem])[:,1]; auc=safe_auc(y[tem],p); ntr=len(trm)
    else:
        T=pd.read_csv(f'{B}/data/trials.csv'); sv=pd.read_csv(f'{B}/data/solvents.csv').set_index('solvent')
        sd=sv.loc[T.solvent,['dielectric','bp_C','hansen_dD','hansen_dP','hansen_dH','kt_alpha','kt_beta','kt_pistar']].values
        X=np.c_[D[T.mol_idx.values],sd]; y=T.y.values; a=T.mol_idx.isin(trm).values; b=T.mol_idx.isin(tem).values
        p=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]; auc=safe_auc(y[b],p); ntr=int(a.sum())
    return dict(task=task,seed=seed,fold=k,frac=frac,model=model,rep=rep,n_train=ntr,auc=auc)
def run_lc():
    jobs=[(t,s,k,fr,m,r) for t in ['T2','T1'] for s in range(3) for k in range(5) for fr in [0.1,0.2,0.3,0.5,0.7,1.0] for m in (['LightGBM','RF','LogReg'] if t=='T2' else ['LightGBM']) for r in range(2 if fr<1 else 1)]
    L=[x for x in Parallel(n_jobs=4)(delayed(lc_job)(*j) for j in jobs) if x]
    L=pd.DataFrame(L); L.to_csv(f'{B}/results/learning_curves.csv',index=False)
    print(L.groupby(['task','model','frac'])[['n_train','auc']].mean().round(3))

if __name__=='__main__': run_lc()
