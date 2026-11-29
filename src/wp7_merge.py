"""Merge pretrained-model predictions; evaluate frozen embeddings and proxy feature with same nested CV (T2)."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from analyze import *
from joblib import Parallel, delayed
M=f'{B}/pretrained_out'
mol=pd.read_csv(f'{B}/data/molecules.csv'); y=mol.T2_label.values; spl=json.load(open(f'{B}/data/splits.json'))
D=pd.read_csv(f'{B}/data/X_rdkit2d.csv').values
emb={'minimol':np.load(f'{M}/emb_minimol.npy'),'molformer':np.load(f'{M}/emb_molformer.npy')}
px=pd.read_csv(f'{M}/proxy.csv').set_index('PID').loc[mol.PID].proxy_score.values[:,None]
pxm=pd.read_csv(f'{M}/proxy_matched.csv').set_index('PID').loc[mol.PID].iloc[:,0].values[:,None]
print('emb shapes',{k:v.shape for k,v in emb.items()}, 'proxy AUC vs label',round(roc_auc_score(y,px.ravel()),3))
FE={'minimol':emb['minimol'],'molformer':emb['molformer'],'rdkit2d+proxy':np.c_[D,px],'rdkit2d+proxy_matched':np.c_[D,pxm]}
jobs=[]
for s in range(10):
    f=np.array(spl[f'scaffold_s{s}'])
    for k in range(5):
        for m,fe in [('LogReg','minimol'),('LightGBM','minimol'),('LogReg','molformer'),('LightGBM','molformer'),('LightGBM','rdkit2d+proxy'),('LightGBM','rdkit2d+proxy_matched'),('RF','rdkit2d+proxy')]: jobs.append((f'scaffold_s{s}',s,k,m,fe))
f=np.array(spl['cluster_loco'])
for k in np.unique(f):
    for m,fe in [('LightGBM','minimol'),('LightGBM','molformer'),('LightGBM','rdkit2d+proxy')]: jobs.append(('cluster_loco',0,int(k),m,fe))
def run(sname,seed,k,m,fe):
    f=np.array(spl[sname]); tr,te=np.where(f!=k)[0],np.where(f==k)[0]
    fac,grid=model_space(m); est,bp,inner=tune_fit(fac,grid,FE[fe][tr],y[tr],mol.scaffold.values[tr],seed)
    return dict(split=sname,seed=seed,fold=k,model=m,feat=fe,idx=te.tolist(),p=est.predict_proba(FE[fe][te])[:,1].tolist(),thr=float(y[tr].mean()),params=str(bp),inner_auc=inner,n_train=len(tr))
R=Parallel(n_jobs=4)(delayed(run)(*j) for j in jobs); pd.to_pickle(R,f'{B}/results/wp7_emb_proxy_raw.pkl')
# combine everything for T2
allR=pd.read_pickle(f'{B}/results/wp2_raw.pkl')+R+pd.read_pickle(f'{M}/tabpfn_T2.pkl')+pd.read_pickle(f'{M}/chemprop_T2.pkl')
P,F=pooled(allR,y); F.to_csv(f'{B}/results/T2_all_per_fold.csv',index=False); P.to_csv(f'{B}/results/T2_all_per_split.csv',index=False)
G=F.groupby(['scheme','split','model','feat']).auc.mean().reset_index()
S=G.groupby(['scheme','model','feat']).auc.agg(['mean','std','count']).reset_index()
S['ci95']=stats.t.ppf(0.975,S['count']-1)*S['std']/np.sqrt(S['count'])
pp=P.groupby(['scheme','model','feat']).auc.mean().rename('auc_pooled').reset_index(); S=S.merge(pp)
S.to_csv(f'{B}/results/T2_all_summary.csv',index=False); pd.set_option('display.width',200)
print(S[S.scheme!='random'].round(3).sort_values(['scheme','mean'],ascending=[True,False]).to_string())
main={('LightGBM','rdkit2d+morgan'),('RF','rdkit2d+morgan'),('LogReg','rdkit2d+morgan'),('kNN-Tanimoto','morgan_bit'),('SVM-Tanimoto','morgan_bit'),('MLP','rdkit2d+morgan'),('TabPFNv2','rdkit2d'),('Chemprop','graph'),('CheMeleon','graph'),('LightGBM','minimol'),('LightGBM','molformer'),('LightGBM','rdkit2d+proxy')}
FM=F[(F.scheme=='scaffold')&F.apply(lambda r:(r.model,r.feat) in main,axis=1)].copy(); FM['name']=FM.model+' | '+FM.feat
W=FM.groupby(['split','name']).auc.mean().unstack()
print(stats.friedmanchisquare(*[W[c] for c in W])); rk=W.rank(axis=1,ascending=False).mean().sort_values(); print(rk.round(2))
rk.to_csv(f'{B}/results/T2_friedman_ranks.csv'); nem=sp.posthoc_nemenyi_friedman(W.values); nem.index=nem.columns=W.columns; nem.to_csv(f'{B}/results/T2_nemenyi.csv')
ref='LightGBM | rdkit2d+morgan'; out=[]
for n in W.columns:
    if n==ref: continue
    a=FM[FM.name==ref].sort_values(['split','fold']).auc.values; b=FM[FM.name==n].sort_values(['split','fold']).auc.values
    d,t,p=nb_ttest(a,b,255,64); out.append(dict(ref=ref,other=n,diff=d,p=p))
O=pd.DataFrame(out); O['p_holm']=np.minimum(1,np.sort(O.p.values)*0+O.p.rank().map(lambda r: len(O)-r+1).values*O.p.values)
print(O.round(4).sort_values('p').to_string()); O.to_csv(f'{B}/results/T2_nb_ttest_all.csv',index=False)
# T1: TabPFN vs LightGBM
T=pd.read_csv(f'{B}/data/trials.csv'); yt=T.y.values
R1=pd.read_pickle(f'{B}/results/wp3_raw.pkl')+pd.read_pickle(f'{M}/tabpfn_T1.pkl')
d1=pd.DataFrame(R1); d1=d1[d1.split.str.startswith('scaffold')|(d1.split=='cluster_loco')]
d1['auc']=[safe_auc(yt[i],np.array(p)) for i,p in zip(d1.idx,d1.p)]
s1=d1.groupby(['split','model','feat']).auc.mean().reset_index(); s1['scheme']=s1.split.str.replace(r'_s\d+$','',regex=True)
print(s1.groupby(['scheme','model','feat']).auc.agg(['mean','std']).round(3).to_string())
a=d1[(d1.model=='LightGBM')&(d1.feat=='mol+solvdesc')&d1.split.str.startswith('scaffold')].sort_values(['split','fold']).auc.values
b=d1[(d1.model=='TabPFNv2')&d1.split.str.startswith('scaffold')].sort_values(['split','fold']).auc.values
print('T1 TabPFN - LightGBM', np.round(nb_ttest(b,a,4568,1142),4))
