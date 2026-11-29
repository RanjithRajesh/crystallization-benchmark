import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, balanced_accuracy_score, brier_score_loss
import lightgbm as lgb
B=__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))

def tanimoto(A,Bm):
    A=A.astype(np.float32); Bm=Bm.astype(np.float32)
    inter=A@Bm.T; return inter/(A.sum(1)[:,None]+Bm.sum(1)[None,:]-inter+1e-9)

class TanimotoKNN(BaseEstimator,ClassifierMixin):
    def __init__(self,k=5,bits=None): self.k=k; self.bits=bits
    def fit(self,X,y): self.X_=X[:,self.bits] if self.bits is not None else X; self.y_=np.asarray(y); self.classes_=np.array([0,1]); return self
    def predict_proba(self,X):
        Xb=X[:,self.bits] if self.bits is not None else X
        S=tanimoto(Xb,self.X_); idx=np.argsort(-S,1)[:,:self.k]
        w=np.take_along_axis(S,idx,1)+1e-6; p=(w*self.y_[idx]).sum(1)/w.sum(1)
        return np.c_[1-p,p]

class TanimotoSVC(BaseEstimator,ClassifierMixin):
    def __init__(self,C=1.0,bits=None,extra=None,gamma=0.0): self.C=C; self.bits=bits; self.extra=extra; self.gamma=gamma
    def _K(self,X,Y):
        Xb=X[:,self.bits] if self.bits is not None else X; Yb=Y[:,self.bits] if self.bits is not None else Y
        return tanimoto(Xb,Yb)
    def fit(self,X,y):
        self.X_=X; self.m_=SVC(C=self.C,kernel='precomputed',probability=True,class_weight='balanced',random_state=0).fit(self._K(X,X),y); self.classes_=self.m_.classes_; return self
    def predict_proba(self,X): return self.m_.predict_proba(self._K(X,self.X_))

def prep(): return [SimpleImputer(strategy='median'),VarianceThreshold(0.0),StandardScaler()]

def model_space(name,bits_idx=None):
    """returns (factory(params)->estimator, list of param dicts) with equal budget of configs"""
    rng=np.random.RandomState(0); N=12
    if name=='Dummy': return (lambda p: DummyClassifier(strategy='prior')),[{}]
    if name=='kNN-Tanimoto':
        return (lambda p: TanimotoKNN(k=p['k'],bits=bits_idx)),[{'k':k} for k in [1,3,5,7,9,11,15,21,31]]
    if name=='SVM-Tanimoto':
        return (lambda p: TanimotoSVC(C=p['C'],bits=bits_idx)),[{'C':c} for c in np.logspace(-2,2,9)]
    if name=='LogReg':
        return (lambda p: make_pipeline(*prep(),LogisticRegression(C=p['C'],penalty=p['pen'],solver='liblinear',max_iter=2000,class_weight='balanced'))), \
            [{'C':c,'pen':pen} for c in np.logspace(-3,1,5) for pen in ['l2','l1']]
    if name=='RF':
        return (lambda p: RandomForestClassifier(n_estimators=300,max_features=p['mf'],min_samples_leaf=p['leaf'],max_depth=p['depth'],class_weight='balanced_subsample',n_jobs=1,random_state=0)), \
            [dict(mf=rng.choice(['sqrt','log2',0.1,0.3]).item() if False else [ 'sqrt','log2',0.1,0.3][rng.randint(4)],leaf=int(rng.choice([1,2,3,5,8,12])),depth=[None,6,10,20][rng.randint(4)]) for _ in range(N)]
    if name=='LightGBM':
        return (lambda p: lgb.LGBMClassifier(n_estimators=p['n'],learning_rate=p['lr'],num_leaves=p['nl'],min_child_samples=p['mcs'],subsample=0.8,subsample_freq=1,colsample_bytree=p['cs'],reg_lambda=p['l2'],class_weight='balanced',verbose=-1,n_jobs=1,random_state=0)), \
            [dict(n=int(rng.choice([100,200,400,800])),lr=float(rng.choice([0.01,0.03,0.1])),nl=int(rng.choice([4,8,16,31])),mcs=int(rng.choice([5,10,20,40])),cs=float(rng.choice([0.1,0.3,0.6])),l2=float(rng.choice([0,1,10]))) for _ in range(N)]
    if name=='MLP':
        return (lambda p: make_pipeline(*prep(),MLPClassifier(hidden_layer_sizes=p['h'],alpha=p['a'],learning_rate_init=1e-3,max_iter=500,early_stopping=True,validation_fraction=0.15,random_state=0))), \
            [dict(h=[(64,),(128,),(256,),(128,64),(256,128)][rng.randint(5)],a=float(10**rng.uniform(-4,1))) for _ in range(N)]
    raise ValueError(name)

def inner_folds(groups,k=3,seed=0):
    rng=np.random.RandomState(seed); ug=pd.Series(groups).value_counts()
    order=sorted(rng.permutation(ug.index),key=lambda g:-ug[g]+rng.rand()*0.5); size=np.zeros(k); fo={}
    for g in order: f=int(np.argmin(size)); fo[g]=f; size[f]+=ug[g]
    f=np.array([fo[g] for g in groups]); return [(np.where(f!=i)[0],np.where(f==i)[0]) for i in range(k)]

def safe_auc(y,p):
    return roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan

def tune_fit(factory,grid,X,y,groups,seed=0):
    if len(grid)==1: return factory(grid[0]).fit(X,y),grid[0],np.nan
    folds=inner_folds(groups,3,seed); best=(-1,None)
    for p in grid:
        pr=np.zeros(len(y)); 
        for tr,te in folds: pr[te]=factory(p).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
        s=safe_auc(y,pr)
        if s>best[0]: best=(s,p)
    return factory(best[1]).fit(X,y),best[1],best[0]

def metrics(y,p,thr=0.5):
    p=np.clip(np.asarray(p,float),0,1)
    yp=(p>=thr).astype(int)
    return dict(auc=safe_auc(y,p),prauc=average_precision_score(y,p) if len(np.unique(y))>1 else np.nan,
                mcc=matthews_corrcoef(y,yp),bacc=balanced_accuracy_score(y,yp),brier=brier_score_loss(y,p),n=len(y),pos=float(np.mean(y)))
