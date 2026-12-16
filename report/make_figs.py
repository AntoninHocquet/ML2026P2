"""Figures and statistics of the report (run from the repository root: python report/make_figs.py)."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
import data as D; from models import get_default_models
from cv_repeated import grouped_folds
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7})
OUT=str(ROOT/'report'/'figs')+'/'; DATA=ROOT/'data'
C={'calcination':'#b6542d','mechanical':'#226f91'}
dfs={k:D.load_dataset(DATA,k) for k in D.KINDS}
# stats
for k,df in dfs.items():
    comp=D.MINERALOGY+D.OXIDES
    print(k,len(df),df[D.CLAY].nunique(),df[D.SOURCE].nunique(),'target',df[D.TARGET].describe().round(1).to_dict())
    print(' rows/clay median',df.groupby(D.CLAY).size().median(),'max',df.groupby(D.CLAY).size().max())
    print(' rows with no composition at all',df[comp].isna().all(1).sum(),' complete mineralogy',df[D.MINERALOGY].notna().all(1).sum(),' complete oxides',df[D.OXIDES].notna().all(1).sum())
    for fs in D.FEATURE_SETS:
        _,cols=D.add_missing_indicators(df,D.feature_list(k,fs)); print(' ',fs,len(cols),'features')
# Fig1 EDA
fig,ax=plt.subplots(1,2,figsize=(3.5,1.6),layout='constrained')
d=dfs['calcination']; ax[0].scatter(d.calcination_temp_c,d[D.TARGET],s=6,alpha=.6,c=C['calcination'])
ax[0].set(xlabel='Calcination temperature (°C)',ylabel='R$^3$ heat 7 d (J/g)')
d=dfs['mechanical']; ax[1].scatter(d.milling_time_min,d[D.TARGET],s=6,alpha=.6,c=C['mechanical'])
ax[1].set(xscale='log',xlabel='Milling time (min, log)')
for a in ax:a.grid(alpha=.2)
fig.savefig(OUT+'eda.pdf'); plt.close()
# Fig2 ablation
s=pd.read_csv(ROOT/'results'/'cv_repeated_summary.csv'); s=s[s.split=='grouped']
models=['Dummy (mean)','Ridge','RandomForest','HistGradientBoosting']; lab=['Mean','Ridge','RF','HGB']
fs=['process','process+mineralogy','all']; fl=['process','+mineralogy','+oxides/LOI']
fig,ax=plt.subplots(1,2,figsize=(3.5,2.0),layout='constrained',sharey=False)
cols=['0.6','#4c72b0','#55a868','#c44e52']
for a,k,t in zip(ax,['calcination','mechanical'],['Calcination','Milling']):
    for j,m in enumerate(models):
        r=s[(s.dataset==k)&(s.model==m)].set_index('feature_set').loc[fs]
        a.errorbar(np.arange(3)+(j-1.5)*.15,r.rmse_mean,yerr=r.rmse_std,fmt='o',ms=3,capsize=1.5,color=cols[j],label=lab[j])
    a.set(xticks=range(3),title=t); a.set_xticklabels(fl,rotation=20); a.grid(alpha=.2)
ax[0].set_ylabel('Grouped-CV RMSE (J/g)'); fig.legend(*ax[0].get_legend_handles_labels(),ncol=4,frameon=False,loc='outside lower center')
fig.savefig(OUT+'ablation.pdf'); plt.close()
# David single GroupKFold check + Fig3 parity (Ridge, all) + negatives
mods=get_default_models()
fig,ax=plt.subplots(1,2,figsize=(3.5,1.8),layout='constrained')
for a,k,t in zip(ax,['calcination','mechanical'],['Calcination','Milling']):
    df,cols_=D.add_missing_indicators(dfs[k],D.feature_list(k,'all')); X,y,g=df[cols_],df[D.TARGET].to_numpy(),df[D.CLAY].to_numpy()
    for n,m in mods.items():
        p=cross_val_predict(m,X,y,cv=list(GroupKFold(5).split(X,y,g)))
        print(k,'GroupKFold single',n,round(np.sqrt(mean_squared_error(y,p)),1),'neg',(p<0).sum())
    # repeated OOF for ridge, seed 0
    folds=grouped_folds(g.astype(str),5,0); p=np.empty(len(y))
    for tr,te in folds: p[te]=clone(mods['Ridge']).fit(X.iloc[tr],y[tr]).predict(X.iloc[te])
    negs=[]
    for sd in range(20):
        q=np.empty(len(y))
        for tr,te in grouped_folds(g.astype(str),5,sd): q[te]=clone(mods['Ridge']).fit(X.iloc[tr],y[tr]).predict(X.iloc[te])
        negs.append((q<0).sum())
    print(k,'ridge negative preds per seed mean',np.mean(negs))
    hi=max(y.max(),p.max())*1.05; a.scatter(y,p,s=5,alpha=.6,c=C[k]); a.plot([-150,hi],[-150,hi],'--',c='.5',lw=.8)
    a.set(xlim=(-150,hi),ylim=(-150,hi),title=t,xlabel='Measured (J/g)',aspect='equal'); a.grid(alpha=.2)
    # ridge coefs full fit
    r=clone(mods['Ridge']).fit(X,y); co=pd.Series(r.named_steps['model'].coef_,index=cols_).sort_values(key=abs,ascending=False)
    print(k,'ridge std coefs\n',co.head(8).round(1))
ax[0].set_ylabel('Predicted, OOF (J/g)')
fig.savefig(OUT+'parity.pdf'); plt.close()
