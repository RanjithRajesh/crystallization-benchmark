import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from analyze import *
T=pd.read_csv(f'{B}/data/trials.csv'); y=T.y.values
R=pd.read_pickle(sys.argv[1] if len(sys.argv)>1 else f'{B}/results/wp3_raw.pkl')
df=pd.DataFrame(R); df['scheme']=df.split.str.replace(r'_s\d+$','',regex=True).str.replace(r'_\d+$','',regex=True)
rows=[]; fold=[]
def topk(idx,p,ks=(1,2,3)):
    d=T.iloc[idx].assign(p=p); out={}
    H={k:[] for k in ks}
    for _,g in d.groupby('mol_idx'):
        if g.y.sum()==0: continue
        g=g.sort_values('p',ascending=False)
        for k in ks: H[k].append(g.y.values[:k].max())
    return {f'hit@{k}':np.mean(v) for k,v in H.items()}
for (sch,spl,m,fe),g in df.groupby(['scheme','split','model','feat']):
    idx=np.concatenate(g.idx.values); p=np.clip(np.concatenate(g.p.values),0,1)
    fa=[safe_auc(y[i],np.array(pp)) for i,pp in zip(g.idx,g.p)]
    r=dict(scheme=sch,split=spl,model=m,feat=fe,auc_pooled=safe_auc(y[idx],p),auc_foldmean=np.nanmean(fa),prauc=average_precision_score(y[idx],p),
           mcc=matthews_corrcoef(y[idx],(p>=0.5).astype(int)),brier=brier_score_loss(y[idx],p))
    if sch!='solvent_loso': r.update(topk(idx,p))
    rows.append(r)
    for i,pp,k in zip(g.idx,g.p,g.fold): fold.append(dict(scheme=sch,split=spl,model=m,feat=fe,fold=k,auc=safe_auc(y[i],np.array(pp))))
P=pd.DataFrame(rows); P.to_csv(f'{B}/results/wp3_per_split.csv',index=False); pd.DataFrame(fold).to_csv(f'{B}/results/wp3_per_fold.csv',index=False)
cols=['auc_foldmean','auc_pooled','prauc','mcc','brier','hit@1','hit@2','hit@3']
S=P.groupby(['scheme','model','feat'])[cols].agg(['mean','std']).round(3)
S.to_csv(f'{B}/results/wp3_summary.csv'); pd.set_option('display.width',260); print(S.to_string())
# random-solvent hit@k expectation
d=T; H={1:[],2:[],3:[]}
for _,g in d.groupby('mol_idx'):
    n=len(g); s=g.y.sum()
    if s==0: continue
    from math import comb
    for k in H: H[k].append(1-comb(n-s,k)/comb(n,k) if n-s>=k else 1.0)
print('random-order expected hit@k (molecules with >=1 success):',{k:round(np.mean(v),3) for k,v in H.items()})
