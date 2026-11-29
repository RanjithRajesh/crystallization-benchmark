"""New figure: overall trial AUC versus within-molecule solvent-ranking AUC (T1, scaffold splits, 10 seeds)."""
import os,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d=pd.read_csv(f'{B}/results/T1_within_molecule.csv',header=[0,1],index_col=[0,1])
name={('LightGBM','mol+solvdesc+solclass'):'LightGBM + solubility class',('LightGBM','mol+solvdesc'):'LightGBM',('RF','mol+solvdesc'):'Random forest',
('PerSolventRF','mol+onehot'):'Per-solvent RF',('LogReg','mol+solvdesc'):'Logistic regression',('MLP','mol+solvdesc'):'MLP',('LightGBM','mol_only'):'LightGBM, molecule only',
('No ML','solvent prior'):'Solvent prior (no ML)',('No ML','solvent x solubility-class prior'):'Solvent × solubility-class prior (no ML)'}
fig,ax=plt.subplots(figsize=(5.6,3.6))
for (m,f),lab in name.items():
    r=d.loc[(m,f)]; noml=m=='No ML'; sol='solubility' in lab
    ax.errorbar(r[('auc_trial','mean')],r[('auc_within_molecule','mean')],xerr=r[('auc_trial','std')],yerr=r[('auc_within_molecule','std')],
                fmt='s' if noml else 'o',color='#c05621' if sol else ('#888888' if noml else '#2b6cb0'),ms=5,capsize=2)
    pos={'LightGBM':(0.734,0.628),'Random forest':(0.738,0.609),'MLP':(0.676,0.603),'Logistic regression':(0.655,0.589),'Per-solvent RF':(0.735,0.580)}
    x0,y0=r[('auc_trial','mean')],r[('auc_within_molecule','mean')]
    if lab in pos: ax.text(*pos[lab],lab,fontsize=6)
    else: ax.annotate(lab,(x0,y0),xytext=(4,3),textcoords='offset points',fontsize=6)
ax.axhline(0.621,ls=':',color='#888888',lw=0.8); ax.axhline(0.5,color='k',lw=0.5)
ax.set_xlabel('Trial-level ROC-AUC (all trials in a test fold)',fontsize=8); ax.set_ylabel('Within-molecule ROC-AUC\n(ranking solvents for one molecule)',fontsize=8)
ax.set_xlim(0.55,0.80); ax.set_ylim(0.48,0.68); ax.tick_params(labelsize=7)
for s in ['top','right']: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(f'{B}/figures/Fig8_within_molecule.png',dpi=300); plt.close(); print('ok')
# Figure 1 (revised): main models, T2 and T1, 10 seeds each
import numpy as np
C1,G='#2b6cb0','#888888'
F2=pd.read_csv(f'{B}/results/T2_all_per_fold.csv'); main2={'kNN-Tanimoto':'morgan_bit','SVM-Tanimoto':'morgan_bit','LogReg':'rdkit2d+morgan','RF':'rdkit2d+morgan','LightGBM':'rdkit2d+morgan','MLP':'rdkit2d+morgan'}
F2=F2[(F2.scheme=='scaffold')&np.array([main2.get(m)==f for m,f in zip(F2.model,F2.feat)])].groupby(['split','model']).auc.mean().unstack()
F2=F2.rename(columns={'LogReg':'Logistic regression','RF':'Random forest','kNN-Tanimoto':'Tanimoto k-NN','SVM-Tanimoto':'Tanimoto SVM'})
F3=pd.read_csv(f'{B}/results/T1_per_split_main.csv').set_index('split').drop(columns='TabPFN v2')
F3=F3.rename(columns={'Per-solvent RF (Pillong)':'Per-solvent RF','RF':'Random forest','LogReg':'Logistic regression'})
fig,axs=plt.subplots(1,2,figsize=(7.4,2.8))
for ax,W,t in [(axs[0],F2,'T2: molecule level (319 molecules)'),(axs[1],F3,'T1: trial level (5,710 trials)')]:
    o=W.mean().sort_values(); m=W.mean()[o.index]; ci=1.96*W.std()[o.index]/np.sqrt(len(W))
    ax.errorbar(m,range(len(m)),xerr=ci,fmt='o',color=C1,capsize=3); ax.set_yticks(range(len(m)),o.index,fontsize=7); ax.set_title(t,fontsize=8)
    ax.set_xlabel('ROC-AUC, scaffold CV (mean, 95% CI, 10 seeds)',fontsize=7); ax.tick_params(axis='x',labelsize=7)
    for s in W.index: ax.scatter(W.loc[s,o.index],range(len(m)),s=4,color=G,alpha=.5,zorder=0)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig(f'{B}/figures/Fig1_models.png',dpi=300); plt.close(); print('fig1 ok')
