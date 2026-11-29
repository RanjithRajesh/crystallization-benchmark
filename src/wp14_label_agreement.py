"""Label agreement between similar molecule pairs (T2 label, success fraction, same-solvent trial outcome)."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import spearmanr
mol=pd.read_csv(f'{B}/data/molecules.csv'); y=mol.T2_label.values; Fb=np.load(f'{B}/data/X_morgan_bit.npy')
S=tanimoto(Fb,Fb); iu=np.triu_indices(len(y),1); sim=S[iu]
T=pd.read_csv(f'{B}/data/trials.csv'); P=T.pivot_table(index='mol_idx',columns='solvent',values='y').reindex(range(len(mol))).values
def same_solvent(a,b):
    A,Bv=P[a],P[b]; m=~np.isnan(A)&~np.isnan(Bv); return (A[m]==Bv[m]).mean()
rows=[dict(threshold='random',pairs=len(sim),share_T2=np.mean(y[iu[0]]==y[iu[1]]),spearman_frac=np.nan,same_solvent_outcome=same_solvent(iu[0],iu[1]))]
for t in [0.5,0.6,0.7,0.8]:
    sel=sim>=t; a,b=iu[0][sel],iu[1][sel]
    rows.append(dict(threshold=t,pairs=int(sel.sum()),share_T2=np.mean(y[a]==y[b]),spearman_frac=spearmanr(mol.success_frac.values[a],mol.success_frac.values[b]).correlation,same_solvent_outcome=same_solvent(a,b)))
R=pd.DataFrame(rows); R.to_csv(f'{B}/results/label_agreement.csv',index=False); print(R.round(3))
