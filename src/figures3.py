import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from figures2 import cd_diagram, plt, pd, np, B, FIG, R
from rdkit import Chem
mol=pd.read_csv(f'{B}/data/molecules.csv'); D=pd.read_csv(f'{B}/data/X_rdkit2d.csv')
# group ablation
A=pd.read_csv(f'{R}/group_ablation.csv')
fig,axs=plt.subplots(1,2,figsize=(7,2.8),sharey=True)
o=A[A.kind=='drop'].sort_values('delta_vs_full').group.tolist()
for ax,kind,t in [(axs[0],'drop','drop one group'),(axs[1],'only','that group only')]:
    s=A[A.kind==kind].set_index('group').loc[o]
    col=['#c05621' if p<0.05 else '#2b6cb0' for p in s.p_holm]
    ax.barh(range(len(o)),s.delta_vs_full,color=col); ax.axvline(0,color='k',lw=.6); ax.set_title(f'ΔAUC vs all descriptors: {t}',fontsize=8)
    for i,(d,n) in enumerate(zip(s.delta_vs_full,s.n_desc)): ax.text(d,i,f' {d:+.3f}',va='center',fontsize=6,ha='left' if d>=0 else 'right')
axs[0].set_yticks(range(len(o)),[f'{g} ({int(n)})' for g,n in zip(o,A[A.kind=="drop"].set_index("group").loc[o].n_desc)]); axs[0].invert_yaxis()
fig.text(0.5,-0.02,'orange: Holm-corrected Nadeau–Bengio p < 0.05 (10 seeds × 5 scaffold folds); number of descriptors in brackets',ha='center',fontsize=6)
plt.tight_layout(); plt.savefig(f'{FIG}/fig9_group_ablation.png'); plt.close()
# permutation importance CD diagram over groups
P=pd.read_csv(f'{R}/perm_importance_folds.csv').set_index(['seed','fold'])
cd_diagram(P,'Descriptor-group permutation importance (ranks of AUC drop, 50 folds)',f'{FIG}/fig10_cd_feature_groups.png')
# SHAP summary (beeswarm style) top 15
SV=np.load(f'{R}/shap_values_10seeds.npy'); g=pd.read_csv(f'{R}/shap_global.csv'); top=g.head(15).feature.tolist(); cols=list(D.columns)
fig,ax=plt.subplots(figsize=(5.2,4.2)); rng=np.random.RandomState(0)
for i,f in enumerate(top[::-1]):
    j=cols.index(f); sv=SV[:,:,j].mean(0); x=D[f].values.astype(float); c=(pd.Series(x).rank(pct=True)).values
    ax.scatter(sv,i+rng.uniform(-0.25,0.25,len(sv)),c=c,cmap='coolwarm',s=4,alpha=.8)
ax.set_yticks(range(15),top[::-1]); ax.axvline(0,color='k',lw=.5); ax.set_xlabel('SHAP value (log-odds of high propensity), mean over 10 seeds')
sm=plt.cm.ScalarMappable(cmap='coolwarm'); plt.colorbar(sm,ax=ax,label='feature value (percentile)',ticks=[0,1])
plt.savefig(f'{FIG}/fig11_shap_summary.png'); plt.close()
# feature correlation heatmap of top 15 + target
C=pd.concat([D[top],mol.success_frac.rename('success fraction')],axis=1).corr(method='spearman')
fig,ax=plt.subplots(figsize=(5.4,4.6)); im=ax.imshow(C.values,cmap='RdBu_r',vmin=-1,vmax=1)
ax.set_xticks(range(len(C)),C.columns,rotation=70,ha='right',fontsize=6); ax.set_yticks(range(len(C)),C.columns,fontsize=6)
plt.colorbar(im,ax=ax,label='Spearman ρ'); ax.set_title('Top-15 SHAP descriptors: inter-correlation and target',fontsize=8)
plt.savefig(f'{FIG}/figS3_feature_corr_heatmap.png'); plt.close()
# AD + conformal
ad=pd.read_csv(f'{R}/review_ad.csv'); cf=pd.read_csv(f'{R}/review_conformal.csv')
from sklearn.metrics import roc_auc_score
ad['bin']=pd.cut(ad.nn,[0,0.55,0.6,0.65,0.7,0.75,0.8,1.0])
b=ad.groupby('bin').apply(lambda g: pd.Series(dict(n=len(g)/10,acc=((g.p>0.5)==g.y).mean(),auc=roc_auc_score(g.y,g.p) if g.y.nunique()>1 else np.nan))).dropna()
fig,axs=plt.subplots(1,2,figsize=(7,2.5))
axs[0].plot(range(len(b)),b.auc,'o-',color='#2b6cb0',label='AUC'); axs[0].plot(range(len(b)),b.acc,'s--',color='#c05621',label='accuracy')
axs[0].set_xticks(range(len(b)),[str(i) for i in b.index],rotation=30,fontsize=6); axs[0].set_xlabel('Tanimoto to nearest training molecule'); axs[0].legend(frameon=False); axs[0].set_ylim(0.4,1)
for i,(nn,c) in enumerate(zip(b.n,b.index)): axs[0].text(i,0.42,f'n={nn:.0f}',ha='center',fontsize=5)
g=cf.groupby('eps')[['coverage','singleton_rate','acc_singletons']].mean()
x=np.arange(len(g)); axs[1].bar(x-0.25,g.coverage,0.25,label='coverage',color='#2b6cb0'); axs[1].bar(x,g.singleton_rate,0.25,label='single-label rate',color='#888888'); axs[1].bar(x+0.25,g.acc_singletons,0.25,label='accuracy of single labels',color='#c05621')
for i,e in enumerate(g.index): axs[1].hlines(1-e,i-0.4,i+0.4,color='k',ls=':')
axs[1].set_xticks(x,[f'{int((1-e)*100)}% target' for e in g.index]); axs[1].legend(frameon=False,fontsize=6); axs[1].set_ylim(0,1)
plt.tight_layout(); plt.savefig(f'{FIG}/fig12_ad_conformal.png'); plt.close(); print('ok')
