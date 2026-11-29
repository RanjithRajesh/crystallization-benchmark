"""Purity sensitivity and continuous-target check with per-fold metrics (fixed-hyperparameter LightGBM, T2, scaffold splits, 10 seeds)."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import spearmanr
mol=pd.read_csv(f'{B}/data/molecules.csv'); y=mol.T2_label.values; Xd=pd.read_csv(f'{B}/data/X_rdkit2d.csv').values
spl=json.load(open(f'{B}/data/splits.json')); pok=mol.purity_ok.values==1; sf=mol.success_frac.values
lo,hi=np.quantile(sf,1/3),np.quantile(sf,2/3)
def lgbm(): return lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=8,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,class_weight='balanced',verbose=-1,n_jobs=4,random_state=0)
R=[]
for s in range(10):
    f=np.array(spl[f'scaffold_s{s}'])
    for k in range(5):
        tr,te=np.where(f!=k)[0],np.where(f==k)[0]; tep=te[pok[te]]; trp=tr[pok[tr]]
        pa=lgbm().fit(Xd[tr],y[tr]).predict_proba(Xd[te])[:,1]
        pp=lgbm().fit(Xd[trp],y[trp]).predict_proba(Xd[tep])[:,1]
        rr=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=8,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,verbose=-1,n_jobs=4,random_state=0).fit(Xd[tr],sf[tr]).predict(Xd[te])
        ext=(sf[te]<lo)|(sf[te]>hi)
        R.append(dict(seed=s,fold=k,auc_all=safe_auc(y[te],pa),auc_all_on_pure=safe_auc(y[tep],pa[pok[te]]),auc_pure_trained=safe_auc(y[tep],pp),
            spearman=spearmanr(rr,sf[te]).correlation,auc_extremes=safe_auc((sf[te]>hi)[ext],rr[ext]),n_te_pure=len(tep)))
R=pd.DataFrame(R); R.to_csv(f'{B}/results/review_purity_regression_perfold.csv',index=False)
print(R.mean().round(3)); print(R.groupby('seed').mean().std().round(3))
