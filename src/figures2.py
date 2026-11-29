import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
B=__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))); FIG=f'{B}/figures'; R=f'{B}/results'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200,'savefig.bbox':'tight'})
Q05={2:1.960,3:2.343,4:2.569,5:2.728,6:2.850,7:2.949,8:3.031,9:3.102,10:3.164,11:3.219,12:3.268,13:3.313,14:3.354,15:3.391}
def cd_diagram(W,title,fn,lower_better=False):
    rk=W.rank(axis=1,ascending=lower_better).mean().sort_values(); k=len(rk); N=len(W)
    cd=Q05[k]*np.sqrt(k*(k+1)/(6*N)); p=stats.friedmanchisquare(*[W[c] for c in W]).pvalue
    fig,ax=plt.subplots(figsize=(7,0.32*k+1.4)); lo,hi=1,k
    ax.set_xlim(lo-0.3,hi+0.3); ax.set_ylim(-0.38*((k+1)//2)-0.4,1.6); ax.axis('off')
    ax.hlines(0,lo,hi,color='k',lw=1)
    for t in range(lo,hi+1): ax.vlines(t,0,0.12,color='k',lw=1); ax.text(t,0.25,str(t),ha='center',fontsize=7)
    ax.hlines(1.15,lo,lo+cd,color='k',lw=1.5); ax.text(lo+cd/2,1.3,f'CD = {cd:.2f}',ha='center',fontsize=7)
    names=list(rk.index); half=(k+1)//2
    for i,(n,r) in enumerate(rk.items()):
        if i<half: y=-0.4-0.38*i; x=lo-0.25; ha='right'
        else: y=-0.4-0.38*(k-1-i); x=hi+0.25; ha='left'
        ax.plot([r,r,x],[0,y,y],color='k',lw=0.7); ax.text(x+(-0.03 if ha=='right' else 0.03),y,f'{n} ({r:.1f})',ha=ha,va='center',fontsize=7)
    # cliques
    vals=rk.values; cl=[]
    for i in range(k):
        j=max([j for j in range(i,k) if vals[j]-vals[i]<=cd])
        if j>i and not any(a<=i and b>=j for a,b in cl): cl.append((i,j))
    for c,(i,j) in enumerate(cl): ax.hlines(-0.15-0.12*c,vals[i]-0.03,vals[j]+0.03,color='#c05621',lw=3)
    ax.set_title(f'{title}\nFriedman p = {p:.1e}, N = {N} repeated splits',fontsize=8)
    plt.savefig(fn); plt.close(); return rk,cd
# T2 CD
F=pd.read_csv(f'{R}/T2_all_per_fold.csv')
main={('LightGBM','rdkit2d+morgan'):'LightGBM',('RF','rdkit2d+morgan'):'RF',('LogReg','rdkit2d+morgan'):'LogReg',('kNN-Tanimoto','morgan_bit'):'kNN-Tanimoto',('SVM-Tanimoto','morgan_bit'):'SVM-Tanimoto',('MLP','rdkit2d+morgan'):'MLP',('TabPFNv2','rdkit2d'):'TabPFN v2',('Chemprop','graph'):'Chemprop (GNN)',('CheMeleon','graph'):'CheMeleon (GNN, pretrained)',('LightGBM','minimol'):'MiniMol + LightGBM',('LightGBM','molformer'):'MolFormer + LightGBM',('LightGBM','rdkit2d+proxy'):'LightGBM + COD proxy'}
F['name']=[main.get((m,f)) for m,f in zip(F.model,F.feat)]; F=F[F.name.notna()&(F.scheme=='scaffold')]
W2=F.groupby(['split','name']).auc.mean().unstack(); cd_diagram(W2,'T2: molecule crystallization propensity (ROC-AUC ranks)',f'{FIG}/fig5_cd_T2.png')
# T1 CD (10 seeds if ext present)
T=pd.read_csv(f'{B}/data/trials.csv'); yt=T.y.values
from sklearn.metrics import roc_auc_score
raw=pd.read_pickle(f'{R}/wp3_raw.pkl')
try: raw+=pd.read_pickle(f'{R}/wp3_ext_raw.pkl')
except Exception: pass
raw+=pd.read_pickle(f'{B}/pretrained_out/tabpfn_T1.pkl')
d=pd.DataFrame(raw); d=d[d.split.str.startswith('scaffold')]
m1={('SolventPrior','mol+onehot'):'Solvent prior (no ML)',('PerSolventRF','mol+onehot'):'Per-solvent RF (Pillong)',('LogReg','mol+solvdesc'):'LogReg',('RF','mol+solvdesc'):'RF',('LightGBM','mol+solvdesc'):'LightGBM',('MLP','mol+solvdesc'):'MLP',('TabPFNv2','mol+solvdesc'):'TabPFN v2'}
d['name']=[m1.get((m,f)) for m,f in zip(d.model,d.feat)]; d=d[d.name.notna()]
d['auc']=[roc_auc_score(yt[i],np.array(p)) for i,p in zip(d.idx,d.p)]
W1a=d.groupby(['split','name']).auc.mean().unstack(); W1a.to_csv(f'{R}/T1_per_split_main.csv')
W1=W1a.drop(columns='TabPFN v2'); cd_diagram(W1,'T1: molecule × solvent trial outcome (ROC-AUC ranks)',f'{FIG}/fig6_cd_T1.png')
cd_diagram(W1a.dropna(),'T1 incl. TabPFN v2 (5 seeds where TabPFN was run)',f'{FIG}/figS4_cd_T1_with_tabpfn.png')
print('T1 splits used',len(W1)); print(W1.mean().sort_values(ascending=False).round(3))
# Heatmap: success rate cluster x solvent
mol=pd.read_csv(f'{B}/data/molecules.csv'); Tm=T.merge(mol[['Cluster']],left_on='mol_idx',right_index=True)
H=Tm.pivot_table(index='Cluster',columns='solvent',values='y',aggfunc='mean')
sv=pd.read_csv(f'{B}/data/solvents.csv').sort_values('hansen_dH'); H=H[sv.solvent]
H=H.loc[H.mean(1).sort_values(ascending=False).index]
fig,ax=plt.subplots(figsize=(7,3.6)); im=ax.imshow(H.values,cmap='viridis',vmin=0,vmax=1,aspect='auto')
ax.set_xticks(range(H.shape[1]),H.columns,rotation=60,ha='right'); ax.set_yticks(range(H.shape[0]),[f'C{c} (n={int((mol.Cluster==c).sum())})' for c in H.index])
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v=H.values[i,j]
        if not np.isnan(v): ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=5,color='w' if v<0.6 else 'k')
plt.colorbar(im,ax=ax,label='success rate (XX or YX)'); ax.set_xlabel('solvent (sorted by Hansen δH)'); ax.set_ylabel('Pillong cluster')
plt.savefig(f'{FIG}/fig7_heatmap_cluster_solvent.png'); plt.close()
# Heatmap: Nemenyi p for T2
import scikit_posthocs as sp
nem=sp.posthoc_nemenyi_friedman(W2.values); nem.index=nem.columns=W2.columns; o=W2.rank(axis=1,ascending=False).mean().sort_values().index; nem=nem.loc[o,o]
fig,ax=plt.subplots(figsize=(5.2,4.4)); im=ax.imshow(nem.values,cmap='RdYlBu',vmin=0,vmax=1)
ax.set_xticks(range(len(o)),o,rotation=70,ha='right',fontsize=6); ax.set_yticks(range(len(o)),o,fontsize=6)
for i in range(len(o)):
    for j in range(len(o)): ax.text(j,i,'*' if nem.values[i,j]<0.05 else '',ha='center',va='center',fontsize=7)
plt.colorbar(im,ax=ax,label='Nemenyi p-value (* p < 0.05)'); ax.set_title('T2 pairwise model comparisons',fontsize=8)
plt.savefig(f'{FIG}/figS1_nemenyi_T2.png'); plt.close()
# Within- vs between-cluster AUC per model
S=pd.read_csv(f'{R}/T2_all_summary.csv'); S=S[S.scheme=='cluster_loco']; S['name']=[main.get((m,f)) for m,f in zip(S.model,S.feat)]; S=S[S.name.notna()].sort_values('auc_pooled')
fig,ax=plt.subplots(figsize=(4.6,3.4)); yy=np.arange(len(S))
ax.hlines(yy,S['mean'],S.auc_pooled,color='#bbbbbb'); ax.scatter(S.auc_pooled,yy,color='#2b6cb0',label='pooled (between + within clusters)',zorder=3); ax.scatter(S['mean'],yy,color='#c05621',label='within a new cluster (fold mean)',zorder=3)
ax.set_yticks(yy,S.name); ax.axvline(0.5,ls=':',color='grey'); ax.set_xlabel('ROC-AUC, leave-one-cluster-out'); ax.legend(frameon=False,fontsize=6,loc='lower right')
plt.savefig(f'{FIG}/fig8_cluster_within_between.png'); plt.close()
# Split statistics: NN similarity distributions
st=pd.read_csv(f'{R}/split_statistics.csv')
fig,axs=plt.subplots(1,2,figsize=(6.4,2.4))
for i,(sch,c) in enumerate([('random','#888888'),('scaffold','#2b6cb0'),('cluster','#c05621')]):
    v=st[st.scheme==sch]; axs[0].boxplot(v.nn_tanimoto_test_median,positions=[i],widths=0.5,patch_artist=True,boxprops=dict(facecolor=c,alpha=.6))
    axs[1].boxplot(v.pos_test,positions=[i],widths=0.5,patch_artist=True,boxprops=dict(facecolor=c,alpha=.6))
for a in axs: a.set_xticks([0,1,2],['random','scaffold','cluster'])
axs[0].set_ylabel('median nearest-neighbour\nTanimoto, test → train'); axs[1].set_ylabel('positive rate in test fold'); axs[1].axhline(0.5,ls=':',color='grey')
plt.tight_layout(); plt.savefig(f'{FIG}/figS2_split_statistics.png'); plt.close()
print('ok')
