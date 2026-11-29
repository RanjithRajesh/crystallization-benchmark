"""Feature importance with rank tests: descriptor-group ablations (drop/keep-only), grouped permutation importance,
SHAP rank stability (Kendall's W), Friedman/Nemenyi + Wilcoxon. T2 (LightGBM, RDKit 2D, fixed mid-grid params, 10 scaffold seeds)."""
import sys,re; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from analyze import *
from joblib import Parallel, delayed
from scipy.stats import wilcoxon, spearmanr
mol=pd.read_csv(f'{B}/data/molecules.csv'); y=mol.T2_label.values; spl=json.load(open(f'{B}/data/splits.json'))
Dd=pd.read_csv(f'{B}/data/X_rdkit2d.csv'); cols=list(Dd.columns); X=Dd.values
def grp(c):
    if c.startswith('fr_'): return 'Functional-group counts'
    if re.match(r'(NumRotatableBonds|FractionCSP3|Kappa3|Phi|NumSpiroAtoms|NumBridgeheadAtoms)$',c): return 'Flexibility & saturation'
    if re.match(r'(TPSA|NumH(Donors|Acceptors)|NHOHCount|NOCount|NumHeteroatoms)$',c): return 'Polarity & H-bonding'
    if re.match(r'(MolLogP|MolMR)$',c) or c.startswith('SlogP_VSA') or c.startswith('SMR_VSA'): return 'Lipophilicity & refractivity'
    if c.startswith(('PEOE_VSA','EState_VSA','VSA_EState','MaxAbsEState','MinAbsEState','MaxEState','MinEState','MaxPartialCharge','MinPartialCharge','MaxAbsPartialCharge','MinAbsPartialCharge','qed','SPS')): return 'Charge & electrotopology'
    if re.search(r'Stereo|Chiral',c): return 'Stereochemistry'
    if re.search(r'Ring|Aromatic|Saturated|Aliphatic',c): return 'Rings & aromaticity'
    if c.startswith(('BCUT2D','AvgIpc','Ipc','BalabanJ','BertzCT','Chi','Kappa','HallKierAlpha','FpDensity')): return 'Topology & shape indices'
    return 'Size & composition'
G=pd.Series({c:grp(c) for c in cols}); GROUPS=sorted(G.unique())
G.to_csv(f'{B}/results/descriptor_groups.csv'); print(G.value_counts())
def lgbm(seed=0): return lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=8,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,class_weight='balanced',verbose=-1,n_jobs=1,random_state=seed)
def job(s,k):
    f=np.array(spl[f'scaffold_s{s}']); tr,te=np.where(f!=k)[0],np.where(f==k)[0]; out=[]
    full=lgbm(s).fit(X[tr],y[tr]); pf=full.predict_proba(X[te])[:,1]; base=safe_auc(y[te],pf)
    out.append(dict(seed=s,fold=k,kind='full',group='all',auc=base))
    rng=np.random.RandomState(s*10+k)
    for g in GROUPS:
        idx=np.where(G.values==g)[0]; keep=np.setdiff1d(np.arange(X.shape[1]),idx)
        out.append(dict(seed=s,fold=k,kind='drop',group=g,auc=safe_auc(y[te],lgbm(s).fit(X[tr][:,keep],y[tr]).predict_proba(X[te][:,keep])[:,1])))
        out.append(dict(seed=s,fold=k,kind='only',group=g,auc=safe_auc(y[te],lgbm(s).fit(X[tr][:,idx],y[tr]).predict_proba(X[te][:,idx])[:,1])))
        drops=[]
        for r in range(5):
            Xp=X[te].copy(); perm=rng.permutation(len(te)); Xp[:,idx]=Xp[perm][:,idx]
            drops.append(base-safe_auc(y[te],full.predict_proba(Xp)[:,1]))
        out.append(dict(seed=s,fold=k,kind='perm',group=g,auc=np.mean(drops)))
    sh=full.booster_.predict(X[te],pred_contrib=True)[:,:-1]
    return out,(s,k,te,sh)
if __name__=='__main__':
    res=Parallel(n_jobs=4)(delayed(job)(s,k) for s in range(10) for k in range(5))
    R=pd.DataFrame([r for o,_ in res for r in o]); R.to_csv(f'{B}/results/importance_runs.csv',index=False)
    # SHAP: per seed mean |shap| over all molecules
    SH=np.zeros((10,len(cols))); SV=np.zeros((10,len(y),len(cols)))
    for _,(s,k,te,sh) in res: SV[s,te]=sh
    for s in range(10): SH[s]=np.abs(SV[s]).mean(0)
    np.save(f'{B}/results/shap_values_10seeds.npy',SV)
    ranks=np.array([pd.Series(SH[s]).rank(ascending=False).values for s in range(10)])
    m,n=ranks.shape; Rsum=ranks.sum(0); W=12*((Rsum-Rsum.mean())**2).sum()/(m**2*(n**3-n))
    top=pd.DataFrame({'feature':cols,'group':G.values,'mean_abs_shap':SH.mean(0),'sd':SH.std(0),'mean_rank':ranks.mean(0),
        'spearman_with_success_frac':[spearmanr(Dd[c],mol.success_frac,nan_policy='omit').correlation for c in cols]}).sort_values('mean_abs_shap',ascending=False)
    top.to_csv(f'{B}/results/shap_global.csv',index=False)
    print(f"Kendall's W of SHAP feature ranks across 10 seeds = {W:.3f}"); print(top.head(15).round(3).to_string())
    full=R[R.kind=='full'].set_index(['seed','fold']).auc
    rows=[]
    for kind in ['drop','only']:
        for g in GROUPS:
            a=R[(R.kind==kind)&(R.group==g)].set_index(['seed','fold']).auc.loc[full.index]
            d,t,p=nb_ttest(a.values,full.values,255,64); rows.append(dict(kind=kind,group=g,n_desc=int((G==g).sum()),auc=a.mean(),delta_vs_full=d,p=p))
    A=pd.DataFrame(rows)
    for kind in ['drop','only']:
        sub=A[A.kind==kind].sort_values('p'); mm=len(sub); A.loc[sub.index,'p_holm']=np.minimum(1,np.maximum.accumulate([(mm-i)*p for i,p in enumerate(sub.p)]))
    A.to_csv(f'{B}/results/group_ablation.csv',index=False); print('full AUC',round(full.mean(),3)); print(A.round(4).sort_values(['kind','delta_vs_full']).to_string())
    P=R[R.kind=='perm'].pivot_table(index=['seed','fold'],columns='group',values='auc')
    fr=stats.friedmanchisquare(*[P[c] for c in P]); print('Permutation importance Friedman',fr)
    wil=pd.DataFrame([dict(group=g,mean_drop=P[g].mean(),wilcoxon_p=wilcoxon(P[g]).pvalue,mean_rank=P.rank(axis=1,ascending=False)[g].mean()) for g in P]).sort_values('mean_rank')
    print(wil.round(4).to_string()); wil.to_csv(f'{B}/results/perm_importance_tests.csv',index=False)
    nem=sp.posthoc_nemenyi_friedman(P.values); nem.index=nem.columns=P.columns; nem.to_csv(f'{B}/results/perm_importance_nemenyi.csv')
    P.to_csv(f'{B}/results/perm_importance_folds.csv')
