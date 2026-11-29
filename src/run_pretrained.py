"""Pretrained-model runs for the crystallinity study (WP5). Run from the crystal_ml folder:
   python mac/run_pretrained.py embeddings|tabpfn_T2|tabpfn_T1|chemprop_T2|all
Outputs go to pretrained_out/. Same saved splits as the classical models."""
import os, sys, json, time, pickle, glob, shutil, subprocess
import numpy as np, pandas as pd, torch
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=f'{B}/pretrained_out'; os.makedirs(OUT,exist_ok=True)
DEV='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
mol=pd.read_csv(f'{B}/data/molecules.csv'); T=pd.read_csv(f'{B}/data/trials.csv')
spl=json.load(open(f'{B}/data/splits.json')); D=pd.read_csv(f'{B}/data/X_rdkit2d.csv')
sv=pd.read_csv(f'{B}/data/solvents.csv').set_index('solvent'); SMI=mol.SMILES.tolist()
OUTER=[f'scaffold_s{s}' for s in range(10)]+['cluster_loco']
SDESC=['dielectric','bp_C','hansen_dD','hansen_dP','hansen_dH','kt_alpha','kt_beta','kt_pistar']
def folds(name):
    f=np.array(spl[name]); return [(int(k),np.where(f!=k)[0],np.where(f==k)[0]) for k in np.unique(f)]
def seed_of(s): return int(s.split('_s')[-1]) if '_s' in s else 0
def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)

def embeddings():
    try:
        from minimol import Minimol
        mm=Minimol(); E=[]
        for i in range(0,len(SMI),64):
            o=mm(SMI[i:i+64]); o=torch.stack(list(o)) if isinstance(o,(list,tuple)) else o
            E.append(o.detach().cpu().numpy() if hasattr(o,'detach') else np.asarray(o))
        E=np.vstack(E); np.save(f'{OUT}/emb_minimol.npy',E); log('MiniMol',E.shape)
    except Exception as e: log('MiniMol failed:',repr(e))
    try:
        from transformers import AutoModel, AutoTokenizer
        name='ibm/MoLFormer-XL-both-10pct'
        tok=AutoTokenizer.from_pretrained(name,trust_remote_code=True)
        m=AutoModel.from_pretrained(name,deterministic_eval=True,trust_remote_code=True).eval()
        E=[]
        with torch.no_grad():
            for i in range(0,len(SMI),32):
                b=tok(SMI[i:i+32],padding=True,return_tensors='pt'); h=m(**b).last_hidden_state; a=b['attention_mask'].unsqueeze(-1)
                E.append(((h*a).sum(1)/a.sum(1)).numpy())
        E=np.vstack(E); np.save(f'{OUT}/emb_molformer.npy',E); log('MolFormer',E.shape)
    except Exception as e: log('MolFormer failed:',repr(e))

def make_tabpfn():
    from tabpfn import TabPFNClassifier
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    try:
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2,device=dev)
    except Exception: return TabPFNClassifier(device=dev)

def tabpfn_T2():
    from sklearn.impute import SimpleImputer
    X=D.values.astype(float); y=mol.T2_label.values; R=[]
    for s in OUTER:
        for k,tr,te in folds(s):
            imp=SimpleImputer(strategy='median').fit(X[tr]); m=make_tabpfn().fit(imp.transform(X[tr]),y[tr])
            p=m.predict_proba(imp.transform(X[te]))[:,1]
            R.append(dict(split=s,seed=seed_of(s),fold=k,model='TabPFNv2',feat='rdkit2d',idx=te.tolist(),p=p.tolist(),thr=float(y[tr].mean()),params='default',inner_auc=np.nan,n_train=len(tr)))
        log('TabPFN T2',s); pickle.dump(R,open(f'{OUT}/tabpfn_T2.pkl','wb'))

def tabpfn_T1():
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    mi=T.mol_idx.values; y=T.y.values; X=np.c_[D.values.astype(float)[mi],sv.loc[T.solvent,SDESC].values]; R=[]
    for s in [f'scaffold_s{i}' for i in range(5)]+['cluster_loco']:
        f=np.array(spl[s])[mi]
        for k in np.unique(f):
            tr,te=np.where(f!=k)[0],np.where(f==k)[0]
            imp=SimpleImputer(strategy='median').fit(X[tr]); m=make_tabpfn().fit(imp.transform(X[tr]),y[tr])
            p=m.predict_proba(imp.transform(X[te]))[:,1]
            R.append(dict(split=s,fold=int(k),model='TabPFNv2',feat='mol+solvdesc',idx=te.tolist(),p=p.tolist(),thr=float(y[tr].mean()),params='default',inner_auc=np.nan))
            log('TabPFN T1',s,k,round(roc_auc_score(y[te],p),3)); pickle.dump(R,open(f'{OUT}/tabpfn_T1.pkl','wb'))

def chemprop_T2():
    y=mol.T2_label.values; work=f'{OUT}/_cp'; R=[]
    def run_cp(tr,te,foundation):
        shutil.rmtree(work,ignore_errors=True); os.makedirs(work)
        pd.DataFrame({'smiles':mol.SMILES.values[tr],'y':y[tr]}).to_csv(f'{work}/train.csv',index=False)
        pd.DataFrame({'smiles':mol.SMILES.values[te]}).to_csv(f'{work}/test.csv',index=False)
        cmd=['chemprop','train','--data-path',f'{work}/train.csv','--task-type','classification','--smiles-columns','smiles','--target-columns','y',
             '--save-dir',f'{work}/m','--epochs','50','--split-sizes','0.85','0.15','0.0','--patience','10','--accelerator','cpu']
        if foundation: cmd+=['--from-foundation','CheMeleon']
        subprocess.run(cmd,check=True,capture_output=True)
        mp=glob.glob(f'{work}/m/**/best*.pt',recursive=True)[0]
        subprocess.run(['chemprop','predict','--test-path',f'{work}/test.csv','--model-paths',mp,'--preds-path',f'{work}/pred.csv','--smiles-columns','smiles','--accelerator','cpu'],check=True,capture_output=True)
        return pd.read_csv(f'{work}/pred.csv')['y'].values
    for s in OUTER:
        for k,tr,te in folds(s):
            for name,fnd in [('Chemprop',False),('CheMeleon',True)]:
                try:
                    p=run_cp(tr,te,fnd)
                    R.append(dict(split=s,seed=seed_of(s),fold=k,model=name,feat='graph',idx=te.tolist(),p=p.tolist(),thr=float(y[tr].mean()),params='foundation' if fnd else 'scratch',inner_auc=np.nan,n_train=len(tr)))
                except subprocess.CalledProcessError as e: log(name,s,k,'failed:',e.stderr.decode()[-800:])
        pickle.dump(R,open(f'{OUT}/chemprop_T2.pkl','wb')); log('chemprop',s,len(R))

if __name__=='__main__':
    part=sys.argv[1] if len(sys.argv)>1 else 'all'
    log('device',DEV,'part',part)
    for name,fn in [('embeddings',embeddings),('tabpfn_T2',tabpfn_T2),('tabpfn_T1',tabpfn_T1),('chemprop_T2',chemprop_T2)]:
        if part in (name,'all'): fn()
