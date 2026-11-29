"""Figure 4 (clusters) as a compact side-by-side layout: (a) success-rate heat map, (b) pooled vs within-cluster AUC."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=f'{B}/results'
plt.rcParams.update({'font.size':7,'axes.spines.top':False,'axes.spines.right':False})
T=pd.read_csv(f'{B}/data/trials.csv'); mol=pd.read_csv(f'{B}/data/molecules.csv')
Tm=T.merge(mol[['Cluster']],left_on='mol_idx',right_index=True)
H=Tm.pivot_table(index='Cluster',columns='solvent',values='y',aggfunc='mean')
sv=pd.read_csv(f'{B}/data/solvents.csv').sort_values('hansen_dH'); H=H[sv.solvent]; H=H.loc[H.mean(1).sort_values(ascending=False).index]
main={('LightGBM','rdkit2d+morgan'):'LightGBM',('RF','rdkit2d+morgan'):'RF',('LogReg','rdkit2d+morgan'):'LogReg',('kNN-Tanimoto','morgan_bit'):'kNN-Tanimoto',('SVM-Tanimoto','morgan_bit'):'SVM-Tanimoto',('MLP','rdkit2d+morgan'):'MLP',('TabPFNv2','rdkit2d'):'TabPFN v2',('Chemprop','graph'):'Chemprop (GNN)',('CheMeleon','graph'):'CheMeleon (GNN, pretrained)',('LightGBM','minimol'):'MiniMol + LightGBM',('LightGBM','molformer'):'MoLFormer + LightGBM',('LightGBM','rdkit2d+proxy'):'LightGBM + COD/ZINC prior'}
S=pd.read_csv(f'{R}/T2_all_summary.csv'); S=S[S.scheme=='cluster_loco']; S['name']=[main.get((m,f)) for m,f in zip(S.model,S.feat)]; S=S[S.name.notna()].sort_values('auc_pooled')
fig=plt.figure(figsize=(7.4,3.1)); gs=fig.add_gridspec(1,4,width_ratios=[1.3,0.04,0.95,1],wspace=0.05)
ax=fig.add_subplot(gs[0]); im=ax.imshow(H.values,cmap='viridis',vmin=0,vmax=1,aspect='auto')
ax.set_xticks(range(H.shape[1]),H.columns,rotation=70,ha='right',fontsize=5.5); ax.set_yticks(range(H.shape[0]),[f'C{c} (n={int((mol.Cluster==c).sum())})' for c in H.index],fontsize=5.5)
ax.set_xlabel('solvent (sorted by Hansen δH)'); ax.set_ylabel('structural cluster')
cb=plt.colorbar(im,cax=fig.add_subplot(gs[1])); cb.set_label('success rate',fontsize=6,labelpad=2); cb.ax.tick_params(labelsize=5.5)
ax.text(-0.32,1.04,'(a)',transform=ax.transAxes,fontsize=10,fontweight='bold')
ax2=fig.add_subplot(gs[3]); yy=np.arange(len(S))
ax2.hlines(yy,S['mean'],S.auc_pooled,color='#bbbbbb'); ax2.scatter(S.auc_pooled,yy,color='#2b6cb0',s=14,label='pooled (between + within clusters)',zorder=3); ax2.scatter(S['mean'],yy,color='#c05621',s=14,label='within a new cluster (fold mean)',zorder=3)
ax2.set_yticks(yy,S.name,fontsize=6); ax2.axvline(0.5,ls=':',color='grey'); ax2.set_xlabel('ROC-AUC, leave-one-cluster-out'); ax2.legend(frameon=False,fontsize=5.5,loc='upper center',bbox_to_anchor=(0.4,-0.18),ncol=1)
ax2.text(-0.75,1.04,'(b)',transform=ax2.transAxes,fontsize=10,fontweight='bold')
plt.savefig(f'{B}/figures/Fig3_clusters.png',dpi=300,bbox_inches='tight'); print('ok')
