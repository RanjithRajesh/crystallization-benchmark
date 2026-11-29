"""Aggregate predictions: per-split pooled metrics, CIs, Friedman/Nemenyi, Nadeau-Bengio corrected t-test."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
from scipy import stats
import scikit_posthocs as sp
def pooled(R,y,keys=('model','feat')):
    df=pd.DataFrame(R); df['scheme']=df.split.str.replace(r'_s\d+$','',regex=True).str.replace(r'_\d+$','',regex=True)
    out=[];fold=[]
    for (sch,spl,*kk),g in df.groupby(['scheme','split',*keys]):
        idx=np.concatenate(g.idx.values); p=np.concatenate(g.p.values)
        thr=np.concatenate([[t]*len(i) for t,i in zip(g.thr,g.idx)])
        yy=y[idx]; m=metrics(yy,p,0.5); m['mcc']=matthews_corrcoef(yy,(p>=thr).astype(int)); m['bacc']=balanced_accuracy_score(yy,(p>=thr).astype(int))
        out.append(dict(scheme=sch,split=spl,**dict(zip(keys,kk)),**m))
        for _,r in g.iterrows():
            yi=y[r.idx]; fold.append(dict(scheme=sch,split=spl,fold=r.fold,**{k:r[k] for k in keys},auc=safe_auc(yi,np.array(r.p)),n_test=len(r.idx),n_train=r.get('n_train',np.nan)))
    return pd.DataFrame(out),pd.DataFrame(fold)
def summary(P,keys=('model','feat')):
    g=P.groupby(['scheme',*keys])
    s=g[['auc','prauc','mcc','bacc','brier']].agg(['mean','std','count'])
    res=[]
    for k,row in s.iterrows():
        d=dict(zip(['scheme',*keys],k))
        for m in ['auc','prauc','mcc','bacc','brier']:
            mu,sd,n=row[(m,'mean')],row[(m,'std')],row[(m,'count')]
            d[m]=mu; d[m+'_ci']=stats.t.ppf(0.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
        d['n_splits']=int(row[('auc','count')]); res.append(d)
    return pd.DataFrame(res)
def nb_ttest(a,b,n_train,n_test):
    """Nadeau & Bengio corrected resampled t-test on paired fold scores"""
    d=np.asarray(a)-np.asarray(b); J=len(d); var=d.var(ddof=1)
    t=d.mean()/np.sqrt((1/J+n_test/n_train)*var); p=2*stats.t.sf(abs(t),J-1); return d.mean(),t,p
def friedman(P,scheme,metric='auc',key='model'):
    W=P[P.scheme==scheme].pivot_table(index='split',columns=key,values=metric)
    st=stats.friedmanchisquare(*[W[c].values for c in W]) if W.shape[1]>2 and W.shape[0]>1 else None
    ranks=W.rank(axis=1,ascending=False).mean().sort_values()
    nem=sp.posthoc_nemenyi_friedman(W.values); nem.index=nem.columns=W.columns
    return st,ranks,nem,W
