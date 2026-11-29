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
