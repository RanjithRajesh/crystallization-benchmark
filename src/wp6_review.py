"""WP6 / referee checks: purity sensitivity, regression target, label-noise ceiling, applicability domain, conformal, SHAP."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
from scipy.stats import spearmanr
from rdkit import DataStructs
mol=pd.read_csv(f'{B}/data/molecules.csv'); y=mol.T2_label.values; D=pd.read_csv(f'{B}/data/X_rdkit2d.csv'); Xd=D.values
Fb=np.load(f'{B}/data/X_morgan_bit.npy'); spl=json.load(open(f'{B}/data/splits.json'))
S=tanimoto(Fb,Fb); np.fill_diagonal(S,0)
def lgbm(): return lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=8,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,class_weight='balanced',verbose=-1,n_jobs=4,random_state=0)
out={}
# 1 purity sensitivity + 2 regression target
pur=[];reg=[];oof=[];ad=[];conf=[];shap=[]
for s in range(10):
    f=np.array(spl[f'scaffold_s{s}'])
    p_all=np.zeros(len(y)); p_pur=np.full(len(y),np.nan); r_all=np.zeros(len(y))
    for k in range(5):
        tr,te=np.where(f!=k)[0],np.where(f==k)[0]
        m=lgbm().fit(Xd[tr],y[tr]); p_all[te]=m.predict_proba(Xd[te])[:,1]
        if s==0:
            shap.append(m.predict_proba(Xd[te],pred_contrib=True) if False else m.booster_.predict(Xd[te],pred_contrib=True)[:,:-1])
        trp=tr[mol.purity_ok.values[tr]==1]; tep=te[mol.purity_ok.values[te]==1]
        p_pur[tep]=lgbm().fit(Xd[trp],y[trp]).predict_proba(Xd[tep])[:,1]
        rr=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=8,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,verbose=-1,n_jobs=4,random_state=0).fit(Xd[tr],mol.success_frac.values[tr])
        r_all[te]=rr.predict(Xd[te])
        nn=S[np.ix_(te,tr)].max(1)
        for j,i in enumerate(te): ad.append(dict(seed=s,nn=nn[j],y=y[i],p=p_all[i]))
        # split-conformal (Mondrian by class), calibration = 25% of training scaffolds
        rng=np.random.RandomState(s*10+k); sc=np.unique(mol.scaffold.values[tr]); cal_s=set(rng.permutation(sc)[:len(sc)//4])
        cal=tr[[x in cal_s for x in mol.scaffold.values[tr]]]; prt=np.setdiff1d(tr,cal)
        mc=lgbm().fit(Xd[prt],y[prt]); pc=mc.predict_proba(Xd[cal])[:,1]; pt=mc.predict_proba(Xd[te])[:,1]
        for eps in [0.1,0.2]:
            sets=[]
            for c in [0,1]:
                a_cal=np.sort(1-(pc[y[cal]==c] if c==1 else 1-pc[y[cal]==c]))
                a_te=1-(pt if c==1 else 1-pt)
                pv=np.array([(np.sum(a_cal>=a)+1)/(len(a_cal)+1) for a in a_te]); sets.append(pv>eps)
            sets=np.array(sets).T
            cov=np.mean(sets[np.arange(len(te)),y[te]]); single=np.mean(sets.sum(1)==1); empty=np.mean(sets.sum(1)==0)
            acc_single=np.mean([sets[i].argmax()==y[te][i] for i in range(len(te)) if sets[i].sum()==1]) if single>0 else np.nan
            conf.append(dict(seed=s,fold=k,eps=eps,coverage=cov,singleton_rate=single,empty_rate=empty,acc_singletons=acc_single))
    m=~np.isnan(p_pur)
    pur.append(dict(seed=s,auc_all=roc_auc_score(y,p_all),auc_purity_only=roc_auc_score(y[m],p_pur[m]),auc_all_on_pure_subset=roc_auc_score(y[m],p_all[m])))
    reg.append(dict(seed=s,spearman=spearmanr(r_all,mol.success_frac).correlation,auc_tertile_extremes=roc_auc_score((mol.success_frac.values>np.quantile(mol.success_frac,2/3))[(mol.success_frac.values<np.quantile(mol.success_frac,1/3))|(mol.success_frac.values>np.quantile(mol.success_frac,2/3))],r_all[(mol.success_frac.values<np.quantile(mol.success_frac,1/3))|(mol.success_frac.values>np.quantile(mol.success_frac,2/3))])))
P=pd.DataFrame(pur); R=pd.DataFrame(reg); A=pd.DataFrame(ad); Cf=pd.DataFrame(conf)
P.to_csv(f'{B}/results/review_purity.csv',index=False); R.to_csv(f'{B}/results/review_regression.csv',index=False); A.to_csv(f'{B}/results/review_ad.csv',index=False); Cf.to_csv(f'{B}/results/review_conformal.csv',index=False)
print('PURITY\n',P.mean().round(3)); print('REGRESSION\n',R.agg(['mean','std']).round(3))
A['bin']=pd.cut(A.nn,[0,0.3,0.4,0.5,0.6,0.7,1.0])
print('AD\n',A.groupby('bin').apply(lambda g: pd.Series(dict(n=len(g)/10,auc=safe_auc(g.y,g.p),acc=((g.p>0.5)==g.y).mean()))).round(3))
print('CONFORMAL\n',Cf.groupby('eps')[['coverage','singleton_rate','empty_rate','acc_singletons']].mean().round(3))
# label-noise ceiling: near-duplicate pairs
iu=np.triu_indices(len(y),1); sim=S[iu]
for t in [0.5,0.6,0.7,0.8]:
    sel=sim>=t; a,b=iu[0][sel],iu[1][sel]
    print(f'pairs Tanimoto>={t}: n={sel.sum()}, label agreement={np.mean(y[a]==y[b]):.3f}, |delta success_frac| median={np.median(np.abs(mol.success_frac.values[a]-mol.success_frac.values[b])):.3f}')
print('random pairs label agreement', np.mean(y[iu[0]]==y[iu[1]]).round(3))
# SHAP (seed 0, mean |contribution|)
Sh=np.vstack(shap); imp=pd.Series(np.abs(Sh).mean(0),index=D.columns).sort_values(ascending=False)
sign=pd.Series([np.corrcoef(Xd[:,i][np.isfinite(Xd[:,i])][:len(Sh)] if False else 0,0)[0,1] if False else 0 for i in range(Xd.shape[1])])
imp.head(20).to_csv(f'{B}/results/review_shap_top20.csv'); print('SHAP top 15\n',imp.head(15).round(4))
for c in imp.head(8).index: print(c, 'spearman with success_frac', round(spearmanr(D[c],mol.success_frac,nan_policy='omit').correlation,3))
