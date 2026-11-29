"""Recompute T2 summary from all saved predictions, including the 10-seed extension of feature variants (wp10)."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from analyze import *
M=f'{B}/pretrained_out' if os.path.exists(f'{B}/pretrained_out') else f'{B}/mac_out'
mol=pd.read_csv(f'{B}/data/molecules.csv'); y=mol.T2_label.values
allR=pd.read_pickle(f'{B}/results/wp2_raw.pkl')+pd.read_pickle(f'{B}/results/wp7_emb_proxy_raw.pkl')+pd.read_pickle(f'{M}/tabpfn_T2.pkl')+pd.read_pickle(f'{M}/chemprop_T2.pkl')+pd.read_pickle(f'{B}/results/wp10_T2_abl_ext.pkl')
P,F=pooled(allR,y); F.to_csv(f'{B}/results/T2_all_per_fold.csv',index=False); P.to_csv(f'{B}/results/T2_all_per_split.csv',index=False)
G=F.groupby(['scheme','split','model','feat']).auc.mean().reset_index()
S=G.groupby(['scheme','model','feat']).auc.agg(['mean','std','count']).reset_index()
S['ci95']=stats.t.ppf(0.975,S['count']-1)*S['std']/np.sqrt(S['count'])
pp=P.groupby(['scheme','model','feat']).auc.mean().rename('auc_pooled').reset_index(); S=S.merge(pp)
for m in ['prauc','mcc','brier']: S=S.merge(P.groupby(['scheme','model','feat'])[m].mean().reset_index())
S.to_csv(f'{B}/results/T2_all_summary.csv',index=False)
print(S[S.scheme=='scaffold'].round(3).sort_values('mean',ascending=False).to_string())
