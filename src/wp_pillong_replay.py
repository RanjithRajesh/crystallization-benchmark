"""Replay of Pillong et al. 2017 protocol (per-solvent RF on Morgan FP, random 50% compound split) vs grouped splits.
Reports per-solvent accuracy and top-k solvent hit rate, plus a no-ML baseline (rank solvents by training success rate).
Note: Pillong also trained on 1,965 private in-house trials, which are not available; this replays the public part only."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
from joblib import Parallel, delayed
mol=pd.read_csv(f'{B}/data/molecules.csv'); T=pd.read_csv(f'{B}/data/trials.csv')
Fb=np.load(f'{B}/data/X_morgan_bit.npy')
SOLV=sorted(T.solvent.unique())
def topk(Tte,score,ks=(1,2,3)):
    out={}; g=Tte.assign(s=score).groupby('mol_idx')
    hits={k:[] for k in ks}
    for _,d in g:
        if d.y.sum()==0: continue          # molecule never crystallised: no solvent can hit
        d=d.sort_values('s',ascending=False)
        for k in ks: hits[k].append(d.y.values[:k].max())
    return {f'hit@{k}':np.mean(v) for k,v in hits.items()}
def one(split,seed,purity):
    rng=np.random.RandomState(seed); M=mol if not purity else mol[mol.purity_ok==1]
    ids=M.index.values
    if split=='random50': te_m=set(rng.choice(ids,len(ids)//2,replace=False))
    elif split=='scaffold50':
        sc=M.scaffold.unique(); rng.shuffle(sc); acc=[];n=0
        for s in sc:
            if n>=len(ids)//2: break
            acc.append(s); n+=(M.scaffold==s).sum()
        te_m=set(M.index[M.scaffold.isin(acc)])
    elif split=='cluster50':
        cl=M.Cluster.unique(); rng.shuffle(cl); acc=[];n=0
        for c in cl:
            if n>=len(ids)//2: break
            acc.append(c); n+=(M.Cluster==c).sum()
        te_m=set(M.index[M.Cluster.isin(acc)])
    Tm=T[T.mol_idx.isin(ids)]; te=Tm.mol_idx.isin(te_m).values; Ttr,Tte=Tm[~te],Tm[te]
    p=np.zeros(len(Tte)); base=np.zeros(len(Tte)); accs={}
    for s in SOLV:
        a,b=(Ttr.solvent==s).values,(Tte.solvent==s).values
        if b.sum()==0: continue
        ytr=Ttr.y.values[a]
        rf=RandomForestClassifier(100,class_weight='balanced',n_jobs=1,random_state=seed).fit(Fb[Ttr.mol_idx.values[a]],ytr)
        p[b]=rf.predict_proba(Fb[Tte.mol_idx.values[b]])[:,1]; base[b]=ytr.mean()
        accs[s]=((p[b]>=0.5)==Tte.y.values[b]).mean()
    r=dict(split=split,seed=seed,purity=purity,mean_solvent_acc=np.mean(list(accs.values())),auc=roc_auc_score(Tte.y,p),
           majority_acc=np.mean([max(Tte.y.values[(Tte.solvent==s).values].mean(),1-Tte.y.values[(Tte.solvent==s).values].mean()) for s in accs]))
    r.update({k+'_RF':v for k,v in topk(Tte,p).items()}); r.update({k+'_solventprior':v for k,v in topk(Tte,base).items()})
    r.update({k+'_random':v for k,v in topk(Tte,rng.rand(len(Tte))).items()})
    return r
if __name__=='__main__':
    R=Parallel(n_jobs=4)(delayed(one)(sp,s,pu) for sp in ['random50','scaffold50','cluster50'] for s in range(30) for pu in [True])
    R=pd.DataFrame(R); R.to_csv(f'{B}/results/pillong_replay.csv',index=False)
    pd.set_option('display.width',250)
    print(R.groupby('split').agg(['mean','std']).drop(columns=['seed','purity'],level=0).round(3).T.to_string())
