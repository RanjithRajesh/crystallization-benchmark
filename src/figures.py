import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B=__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))); FIG=f'{B}/figures'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
C1,C2,C3,G='#2b6cb0','#c05621','#2f855a','#888888'
# Fig2 model comparison T2 and T1
F2=pd.read_csv(f'{B}/results/wp2_per_fold.csv'); main2={'kNN-Tanimoto':'morgan_bit','SVM-Tanimoto':'morgan_bit','LogReg':'rdkit2d+morgan','RF':'rdkit2d+morgan','LightGBM':'rdkit2d+morgan','MLP':'rdkit2d+morgan'}
F2=F2[(F2.scheme=='scaffold')&np.array([main2.get(m)==f for m,f in zip(F2.model,F2.feat)])].groupby(['split','model']).auc.mean().unstack()
F3=pd.read_csv(f'{B}/results/wp3_per_fold.csv'); main3={'SolventPrior':'mol+onehot','PerSolventRF':'mol+onehot','LogReg':'mol+solvdesc','RF':'mol+solvdesc','LightGBM':'mol+solvdesc','MLP':'mol+solvdesc'}
F3=F3[(F3.scheme=='scaffold')&np.array([main3.get(m)==f for m,f in zip(F3.model,F3.feat)])].groupby(['split','model']).auc.mean().unstack()
fig,axs=plt.subplots(1,2,figsize=(7,2.8))
for ax,W,t in [(axs[0],F2,'T2 molecule propensity (319)'),(axs[1],F3,'T1 molecule × solvent trial (5,710)')]:
    o=W.mean().sort_values(); m=W.mean()[o.index]; ci=1.96*W.std()[o.index]/np.sqrt(len(W))
    ax.errorbar(m,range(len(m)),xerr=ci,fmt='o',color=C1,capsize=3); ax.set_yticks(range(len(m)),o.index); ax.set_title(t,fontsize=9); ax.set_xlabel('ROC-AUC, scaffold CV (mean, 95% CI)')
    for s in W.index: ax.scatter(W.loc[s,o.index],range(len(m)),s=4,color=G,alpha=.5,zorder=0)
plt.tight_layout(); plt.savefig(f'{FIG}/fig2_models.png'); plt.close()
# Fig3 learning curves
LC=pd.read_csv(f'{B}/results/learning_curves.csv')
fig,axs=plt.subplots(1,2,figsize=(7,2.6))
for m,c in [('RF',C1),('LightGBM',C2),('LogReg',C3)]:
    g=LC[(LC.task=='T2')&(LC.model==m)].groupby('frac').agg(n=('n_train','mean'),a=('auc','mean'),s=('auc','std'),k=('auc','size'))
    axs[0].errorbar(g.n,g.a,yerr=1.96*g.s/np.sqrt(g.k),marker='o',color=c,label=m,capsize=2)
g=LC[LC.task=='T1'].groupby('frac').agg(n=('n_train','mean'),a=('auc','mean'),s=('auc','std'),k=('auc','size'))
axs[1].errorbar(g.n,g.a,yerr=1.96*g.s/np.sqrt(g.k),marker='o',color=C2,label='LightGBM',capsize=2)
axs[0].set_xlabel('training molecules'); axs[1].set_xlabel('training trials'); [a.set_ylabel('ROC-AUC') for a in axs]; axs[0].legend(frameon=False); axs[0].set_title('T2',fontsize=9); axs[1].set_title('T1',fontsize=9)
plt.tight_layout(); plt.savefig(f'{FIG}/fig3_learning_curves.png'); plt.close()
# Fig4 Pillong replay hit@3 and accuracy
P=pd.read_csv(f'{B}/results/pillong_replay.csv'); sp=['random50','scaffold50','cluster50']; lab=['Random 50%\n(Pillong)','Scaffold 50%','Cluster 50%']
fig,axs=plt.subplots(1,2,figsize=(7,2.6)); x=np.arange(3)
for j,(col,c,l) in enumerate([('hit@3_RF',C2,'Per-solvent RF'),('hit@3_solventprior',C1,'No ML: best solvents overall'),('hit@3_random',G,'Random solvents')]):
    g=P.groupby('split')[col].agg(['mean','std']).loc[sp]; axs[0].bar(x+(j-1)*0.26,g['mean'],0.26,yerr=g['std'],color=c,label=l,capsize=2)
axs[0].set_xticks(x,lab); axs[0].set_ylim(0.6,1); axs[0].set_ylabel('hit rate, top-3 solvents'); axs[0].legend(frameon=False,fontsize=7,loc='upper right')
g=P.groupby('split')[['mean_solvent_acc','majority_acc']].mean().loc[sp]
axs[1].bar(x-0.18,g.mean_solvent_acc,0.36,color=C2,label='Per-solvent RF accuracy'); axs[1].bar(x+0.18,g.majority_acc,0.36,color=G,label='Majority-class accuracy')
axs[1].set_xticks(x,lab); axs[1].set_ylim(0.4,0.75); axs[1].legend(frameon=False,fontsize=7); axs[1].set_ylabel('mean accuracy per solvent')
plt.tight_layout(); plt.savefig(f'{FIG}/fig4_pillong_replay.png'); plt.close()
print('ok')
