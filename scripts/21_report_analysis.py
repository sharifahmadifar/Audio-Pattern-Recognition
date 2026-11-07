"""Reproducible report extension; run from any directory. No audio required."""
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.stats import chi2, binomtest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, classification_report, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/report_analysis';OUT.mkdir(exist_ok=True)
fpath=ROOT/'outputs/stage17/features.csv'; ppath=ROOT/'outputs/stage17/predictions.csv'
df=pd.read_csv(fpath);pred=pd.read_csv(ppath)
assert len(df)==400 and df.filename.is_unique
classes=sorted(df.category.unique()); rows=[]; seed_rows=[]
SEEDS=list(range(20))
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans'})
with threadpool_limits(limits=1):
 for name,prefixes in [('MFCC',('mfcc_',)),('Combined',('mfcc_','time_','spec_'))]:
  cols=[c for c in df if c.startswith(prefixes)];X=StandardScaler().fit_transform(df[cols])
  assert np.isfinite(X).all()
  for seed in SEEDS:
   fitted=KMeans(n_clusters=10,n_init=10,random_state=seed,algorithm='lloyd').fit(X)
   seed_rows.append(dict(representation=name,seed=seed,n_features=len(cols),ARI=adjusted_rand_score(df.category,fitted.labels_),NMI=normalized_mutual_info_score(df.category,fitted.labels_,average_method='arithmetic'),inertia=fitted.inertia_))
  km=KMeans(n_clusters=10,n_init=10,random_state=42,algorithm='lloyd').fit(X)
  pc=PCA(n_components=2,svd_solver='full').fit(X); xy=pc.transform(X)
  rows.append(dict(representation=name,n_features=len(cols),ARI=adjusted_rand_score(df.category,km.labels_),NMI=normalized_mutual_info_score(df.category,km.labels_,average_method='arithmetic'),PCA_variance=pc.explained_variance_ratio_.sum()))
  result=df[['filename','category','fold']].copy();result['cluster']=km.labels_;result['PC1']=xy[:,0];result['PC2']=xy[:,1];result.to_csv(OUT/f'{name}_assignments.csv',index=False)
  ct=pd.crosstab(pd.Series(km.labels_,name='cluster'),df.category).reindex(index=range(10),columns=classes,fill_value=0);assert ct.values.sum()==400
  ct.to_csv(OUT/f'{name}_contingency.csv')
  fig,axes=plt.subplots(1,2,figsize=(10,3.25),sharex=True,sharey=True)
  for k in range(10):
   mask=km.labels_==k;axes[0].scatter(xy[mask,0],xy[mask,1],s=15,alpha=.8,color=plt.get_cmap('tab10')(k),label=str(k))
   mask=df.category.eq(classes[k]).values;axes[1].scatter(xy[mask,0],xy[mask,1],s=15,alpha=.8,color=plt.get_cmap('tab10')(k),label=classes[k].replace('_',' '))
  axes[0].set_title(f'{name}: K-means assignments');axes[1].set_title(f'{name}: true classes')
  axes[0].legend(ncol=5,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,columnspacing=1.2)
  axes[1].legend(fontsize=7.5,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,columnspacing=.8,handletextpad=.4)
  for ax in axes:ax.set_xlabel(f'PC1 ({pc.explained_variance_ratio_[0]:.1%})');ax.grid(alpha=.15)
  axes[0].set_ylabel(f'PC2 ({pc.explained_variance_ratio_[1]:.1%})');fig.subplots_adjust(left=.07,right=.99,top=.9,bottom=.32,wspace=.16);fig.savefig(OUT/f'{name}_PCA_panels.png',dpi=220);plt.close(fig)
pd.DataFrame(rows).to_csv(OUT/'clustering_metrics.csv',index=False)
seed_results=pd.DataFrame(seed_rows);seed_results.to_csv(OUT/'clustering_seed_metrics.csv',index=False)
stability=seed_results.groupby('representation',sort=False).agg(n_features=('n_features','first'),n_seeds=('seed','count'),ARI_mean=('ARI','mean'),ARI_sd=('ARI','std'),NMI_mean=('NMI','mean'),NMI_sd=('NMI','std'))
stability.to_csv(OUT/'clustering_stability.csv')
paired=seed_results.query("representation=='MFCC'").merge(seed_results.query("representation=='Combined'"),on='seed',suffixes=('_mfcc','_combined'),validate='one_to_one')
for metric in ['ARI','NMI']:paired[metric+'_delta']=paired[metric+'_combined']-paired[metric+'_mfcc']
paired.to_csv(OUT/'clustering_paired_seeds.csv',index=False)
a=pred.query("feature_set=='MFCC' and model=='SVM_RBF'")
b=pred.query("feature_set=='Combined' and model=='SVM_RBF'")
x=a.merge(b,on='filename',suffixes=('_mfcc','_combined'),validate='one_to_one');assert len(x)==400
assert x.true_class_mfcc.equals(x.true_class_combined) and x.fold_mfcc.equals(x.fold_combined)
old=x.prediction_mfcc.eq(x.true_class_mfcc);new=x.prediction_combined.eq(x.true_class_combined)
corrected=int((~old&new).sum());regressed=int((old&~new).sum());discordant=corrected+regressed
stat=max(0,abs(corrected-regressed)-1)**2/discordant if discordant else 0.
tests=dict(both_correct=int((old&new).sum()),both_wrong=int((~old&~new).sum()),corrected=corrected,new_errors=regressed,chi2_corrected=stat,p_asymptotic=float(chi2.sf(stat,1)),p_exact=float(binomtest(corrected,corrected+regressed,.5).pvalue),caveat='Nominal paired OOF test; overlapping fold training sets and post-hoc comparison limit confirmatory inference.')
(OUT/'mcnemar.json').write_text(json.dumps(tests,indent=2))
cr=classification_report(b.true_class,b.prediction,labels=classes,output_dict=True,zero_division=0)
pd.DataFrame([dict(class_name=c,**cr[c]) for c in classes]).to_csv(OUT/'per_class_metrics.csv',index=False)
importance_path=ROOT/'outputs/stage18/importance_summary.csv'
imp_all=pd.read_csv(importance_path)
def feature_label(name):
 if name.startswith('mfcc_'):
  _,number,stat=name.split('_');return f'MFCC c{int(number)-1} '+('mean' if stat=='mean' else 'SD')
 labels={'time_rms':'RMS','time_zcr':'Zero-crossing rate','spec_centroid':'Spectral centroid','spec_bandwidth':'Spectral bandwidth','spec_rolloff85':'85% rolloff','spec_flatness':'Spectral flatness'}
 stem,stat=name.rsplit('_',1);return labels[stem]+' '+('mean' if stat=='mean' else 'SD')
top=[];fig,axes=plt.subplots(1,2,figsize=(10,3.65))
for ax,model,color in zip(axes,['SVM_RBF','Random_Forest'],['#245c7c','#9b5527']):
 part=imp_all[(imp_all.kind=='feature')&(imp_all.model==model)].sort_values(['importance_mean','name'],ascending=[False,True]).head(10).copy()
 part['rank']=range(1,11);part['label']=part.name.map(feature_label);top.append(part)
 ax.barh(part.label,part.importance_mean,color=color,height=.68)
 ax.invert_yaxis();ax.axvline(0,color='black',lw=.5);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 ax.set_title('RBF-SVM' if model=='SVM_RBF' else 'Random Forest');ax.set_xlabel('Mean held-out macro-F1 decrease')
 ax.tick_params(axis='y',labelsize=9);ax.tick_params(axis='x',labelsize=9)
 ax.set_xlim(0,max(part.importance_mean)*1.12)
fig.tight_layout(w_pad=2.5);fig.savefig(OUT/'top10_importance.png',dpi=240);plt.close(fig)
pd.concat(top).to_csv(OUT/'top10_importance.csv',index=False)
imp=imp_all;names=['mfcc_01_mean','time_rms_std','mfcc_02_mean','time_rms_mean','spec_rolloff85_mean']
imp=imp[(imp.kind=='feature')&imp.name.isin(names)].pivot(index='name',columns='model',values='importance_mean').reindex(names);assert imp.notna().all().all();imp.to_csv(OUT/'importance_table.csv')
# Validate archived evidence; this is not a new supervised training run.
abl=pd.read_csv(ROOT/'outputs/stage19/predictions.csv');keys=['feature_set','model','fold','filename']
assert len(pred)==2400 and len(abl)==4000
for data in [pred,abl]:
 assert not data.duplicated(keys).any()
 assert data.groupby(['feature_set','model']).size().eq(400).all()
 assert data.groupby(['feature_set','model','fold']).size().eq(80).all()
merged=pred.merge(abl,on=keys,suffixes=('_main','_ablation'),validate='one_to_one')
assert len(merged)==2400 and merged.true_class_main.equals(merged.true_class_ablation)
assert merged.prediction_main.equals(merged.prediction_ablation)
repro=pd.read_csv(ROOT/'outputs/stage18/reproduction_checks.csv')
assert len(repro)==10 and repro.mismatches.eq(0).all()
assert not repro.duplicated(['model','fold']).any()
combined_pred=pred[pred.feature_set.eq('Combined')]
checked_predictions=0
for r in repro.itertuples():
 test=combined_pred[(combined_pred.model==r.model)&(combined_pred.fold==r.fold)]
 assert len(test)==80
 assert np.isclose(test.true_class.eq(test.prediction).mean(),r.accuracy)
 assert np.isclose(f1_score(test.true_class,test.prediction,average='macro'),r.macro_f1)
 checked_predictions+=len(test)
repeat=pd.read_csv(ROOT/'outputs/stage18/permutation_repeats.csv')
assert len(repeat)==2050 and np.allclose(repeat.baseline_macro_f1-repeat.permuted_macro_f1,repeat.importance)
recomputed_folds=repeat.groupby(['model','kind','name','fold'],as_index=False).importance.mean()
assert len(recomputed_folds)==410
recomputed_summary=recomputed_folds.groupby(['model','kind','name'],as_index=False).agg(importance_mean=('importance','mean'),importance_fold_sd=('importance','std'))
comp=imp_all.merge(recomputed_summary,on=['model','kind','name'],suffixes=('_stored','_recalculated'),validate='one_to_one')
assert len(comp)==82
for metric in ['importance_mean','importance_fold_sd']:assert np.allclose(comp[metric+'_stored'],comp[metric+'_recalculated'],atol=1e-12,rtol=1e-10)
rf=pred.query("model=='Random_Forest' and feature_set in ['MFCC','Combined']").copy();rf['correct']=rf.true_class.eq(rf.prediction)
rf_folds=rf.groupby(['fold','feature_set']).correct.sum().unstack();rf_folds['delta_correct']=rf_folds.Combined-rf_folds.MFCC
rf_folds.to_csv(OUT/'forest_fold_comparison.csv')
errors=b[b.true_class.ne(b.prediction)].groupby(['true_class','prediction']).size().reset_index(name='count').sort_values(['count','true_class','prediction'],ascending=[False,True,True])
errors.to_csv(OUT/'svm_directional_errors.csv',index=False)
audit={'main_predictions':len(pred),'ablation_predictions':len(abl),'overlapping_predictions':len(merged),'overlap_mismatches':0,'archived_combined_reproduction_fits':len(repro),'archived_combined_reproduction_predictions':checked_predictions,'archived_combined_reproduction_mismatches':int(repro.mismatches.sum()),'permutation_repeat_records_verified':len(repeat),'permutation_summary_records_verified':len(comp),'forest_folds_improved':int((rf_folds.delta_correct>0).sum()),'forest_folds_worse':int((rf_folds.delta_correct<0).sum()),'combined_ARI_higher_seeds':int((paired.ARI_delta>0).sum()),'combined_NMI_higher_seeds':int((paired.NMI_delta>0).sum()),'scope':'Archived prediction consistency and analysis recalculation; no supervised retraining or full-waveform extraction in this script.'}
(OUT/'consistency_audit.json').write_text(json.dumps(audit,indent=2))
(OUT/'provenance.json').write_text(json.dumps({'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'features_sha256':hashlib.sha256(fpath.read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(ppath.read_bytes()).hexdigest(),'importance_sha256':hashlib.sha256(importance_path.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'kmeans':{'k':10,'n_init':10,'display_random_state':42,'stability_random_states':SEEDS,'algorithm':'lloyd','init':'k-means++','tol':1e-4,'max_iter':300,'sd_ddof':1},'PCA':'full SVD; display only','scaling':'fit separately on all 400 samples for each unsupervised representation'},indent=2))
print(stability.to_string());print(tests);print(audit);print(rf_folds.to_string())
