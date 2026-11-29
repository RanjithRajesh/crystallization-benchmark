"""Revised figures: fixed label overlap (ablation), legend placement (conformal), and labelled multi-panel composites for the manuscript."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from figures2 import plt, pd, np, B, FIG, R
from sklearn.metrics import roc_auc_score
import matplotlib.image as mpimg
C1,C2,G='#2b6cb0','#c05621','#888888'
# Fig 9 ablation, no overlap
A=pd.read_csv(f'{R}/group_ablation.csv'); o=A[A.kind=='drop'].sort_values('delta_vs_full').group.tolist()
fig,axs=plt.subplots(1,2,figsize=(7.4,3.0),sharey=True,gridspec_kw={'wspace':0.12})
for ax,kind,t,xl in [(axs[0],'drop','Drop one group',(-0.032,0.012)),(axs[1],'only','Use that group only',(-0.17,0.035))]:
    s=A[A.kind==kind].set_index('group').loc[o]
    col=[C2 if p<0.05 else C1 for p in s.p_holm]
    ax.barh(range(len(o)),s.delta_vs_full,color=col,height=0.7); ax.axvline(0,color='k',lw=.6); ax.set_title(t,fontsize=8); ax.set_xlim(*xl)
    for i,d in enumerate(s.delta_vs_full): ax.text(d+(0.0008 if kind=='drop' else 0.004)*(1 if d>=0 else -1),i,f'{d:+.3f}',va='center',fontsize=6,ha='left' if d>=0 else 'right')
    ax.set_xlabel('ΔAUC relative to all descriptors',fontsize=7)
axs[0].set_yticks(range(len(o)),[f'{g} ({int(n)})' for g,n in zip(o,A[A.kind=="drop"].set_index("group").loc[o].n_desc)],fontsize=7); axs[0].invert_yaxis()
plt.savefig(f'{FIG}/fig9_group_ablation.png'); plt.close()
# Fig 12 AD + conformal
ad=pd.read_csv(f'{R}/review_ad.csv'); cf=pd.read_csv(f'{R}/review_conformal.csv')
ad['bin']=pd.cut(ad.nn,[0,0.55,0.6,0.65,0.7,0.75,0.8,1.0])
b=ad.groupby('bin').apply(lambda g: pd.Series(dict(n=len(g)/10,acc=((g.p>0.5)==g.y).mean(),auc=roc_auc_score(g.y,g.p)))).dropna()
fig,axs=plt.subplots(1,2,figsize=(7.4,2.7))
axs[0].plot(range(len(b)),b.auc,'o-',color=C1,label='ROC-AUC'); axs[0].plot(range(len(b)),b.acc,'s--',color=C2,label='accuracy')
labs=['<0.55','0.55–0.60','0.60–0.65','0.65–0.70','0.70–0.75','0.75–0.80','≥0.80']
axs[0].set_xticks(range(len(b)),labs,rotation=30,fontsize=6); axs[0].set_xlabel('Tanimoto similarity to nearest training molecule',fontsize=7); axs[0].legend(frameon=False,fontsize=7,loc='upper left'); axs[0].set_ylim(0.4,1)
for i,nn in enumerate(b.n): axs[0].text(i,0.43,f'n={nn:.0f}',ha='center',fontsize=5)
g=cf.groupby('eps')[['coverage','singleton_rate','acc_singletons']].mean(); x=np.arange(len(g))
axs[1].bar(x-0.25,g.coverage,0.25,label='coverage',color=C1); axs[1].bar(x,g.singleton_rate,0.25,label='single-label rate',color=G); axs[1].bar(x+0.25,g.acc_singletons,0.25,label='accuracy of single labels',color=C2)
for i,e in enumerate(g.index): axs[1].hlines(1-e,i-0.4,i+0.4,color='k',ls=':',lw=1)
axs[1].set_xticks(x,[f'target coverage {int((1-e)*100)}%' for e in g.index],fontsize=7); axs[1].set_ylim(0,1.25); axs[1].set_yticks([0,0.2,0.4,0.6,0.8,1.0])
axs[1].legend(frameon=False,fontsize=6,ncol=3,loc='upper center')
plt.tight_layout(); plt.savefig(f'{FIG}/fig12_ad_conformal.png'); plt.close()
# composites
def comp(files,out,ncol=1,widths=None):
    ims=[mpimg.imread(f'{FIG}/{f}') for f in files]
    if ncol==1:
        hs=[i.shape[0]/i.shape[1] for i in ims]; fig=plt.figure(figsize=(7.4,7.4*sum(hs)))
        gs=fig.add_gridspec(len(ims),1,height_ratios=hs,hspace=0.02)
        axs=[fig.add_subplot(gs[k]) for k in range(len(ims))]
    else:
        h=max(i.shape[0]/i.shape[1]*w for i,w in zip(ims,widths)); fig=plt.figure(figsize=(7.4,7.4*h/sum(widths)))
        gs=fig.add_gridspec(1,len(ims),width_ratios=widths,wspace=0.02); axs=[fig.add_subplot(gs[k]) for k in range(len(ims))]
    for k,(ax,im) in enumerate(zip(axs,ims)):
        ax.imshow(im); ax.axis('off'); ax.text(0.0,1.0,f'({"abcdef"[k]})',transform=ax.transAxes,fontsize=11,fontweight='bold',va='top')
    plt.savefig(f'{FIG}/{out}',dpi=300,bbox_inches='tight'); plt.close()
comp(['fig6_cd_T1.png','fig5_cd_T2.png'],'Fig2_cd.png')
comp(['fig7_heatmap_cluster_solvent.png','fig8_cluster_within_between.png'],'Fig3_clusters.png')
comp(['fig12_ad_conformal.png'],'Fig5_ad_conformal.png')
comp(['fig9_group_ablation.png','fig10_cd_feature_groups.png'],'Fig6ab_importance.png')
comp(['fig6ab_dummy.png'] if False else ['fig11_shap_summary.png','figS3_feature_corr_heatmap.png'],'Fig7_shap_corr.png',ncol=2,widths=[1.1,1])
print('ok')
