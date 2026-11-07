"""Group ablation on fixed official folds. No hyperparameter selection."""
from pathlib import Path
import argparse,json,hashlib,platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=ap.parse_args()
 src=args.root/'outputs/stage17';out=args.root/'outputs/stage19';out.mkdir(parents=True,exist_ok=True)
 (out/'stage19_report.md').unlink(missing_ok=True)
 df=pd.read_csv(src/'features.csv');previous=pd.read_csv(src/'predictions.csv')
 groups={g:[c for c in df if c.startswith(p)] for g,p in [('MFCC','mfcc_'),('Temporal','time_'),('Spectral','spec_')]}
 assert [len(v) for v in groups.values()]==[26,4,8]
 assert len(df)==400 and df.filename.nunique()==400 and df.category.nunique()==10
 assert pd.crosstab(df.category,df.fold).eq(8).all().all()
 sets={'MFCC':groups['MFCC'],'Temporal_Spectral':groups['Temporal']+groups['Spectral'],
       'MFCC_Temporal':groups['MFCC']+groups['Temporal'],'MFCC_Spectral':groups['MFCC']+groups['Spectral'],
       'Combined':groups['MFCC']+groups['Temporal']+groups['Spectral']}
 # Preserve original column order: Forest feature subsampling depends on ordering.
 for name in sets: sets[name]=[c for c in df if c in sets[name]]
 estimators={'SVM_RBF':make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')),
             'Random_Forest':RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=2)}
 scores=[];preds=[];checks=[];fits=0
 for fs,cols in sets.items():
  X=df[cols].to_numpy(float);y=df.category.to_numpy();folds=df.fold.to_numpy()
  assert np.isfinite(X).all()
  for name,est in estimators.items():
   for fold in range(1,6):
    train=folds!=fold;test=folds==fold
    model=clone(est).fit(X[train],y[train]);p=model.predict(X[test]);fits+=1
    scores.append(dict(feature_set=fs,model=name,fold=fold,n_features=len(cols),accuracy=accuracy_score(y[test],p),macro_f1=f1_score(y[test],p,average='macro',zero_division=0)))
    preds.extend(dict(feature_set=fs,model=name,fold=fold,filename=f,true_class=t,prediction=z) for f,t,z in zip(df.loc[test,'filename'],y[test],p))
    if fs in ['MFCC','Temporal_Spectral','Combined']:
     ref=previous[(previous.feature_set==fs)&(previous.model==name)&(previous.fold==fold)].set_index('filename')
     assert len(ref)==80 and ref.index.is_unique and set(ref.index)==set(df.loc[test,'filename'])
     ref=ref.loc[df.loc[test,'filename']]
     assert np.array_equal(ref.true_class.to_numpy(),y[test])
     mismatches=int(np.sum(p!=ref.prediction.to_numpy()))
     checks.append(dict(feature_set=fs,model=name,fold=fold,mismatches=mismatches))
     if mismatches:
      pd.DataFrame(checks).to_csv(out/'reproduction_checks.csv',index=False)
      raise RuntimeError('Historical predictions differ; do not mix environments without review.')
   print(fs,name,'complete',flush=True)
 s=pd.DataFrame(scores);p=pd.DataFrame(preds)
 summary=s.groupby(['feature_set','model'],as_index=False).agg(n_features=('n_features','first'),accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'))
 combined=s[s.feature_set=='Combined'][['model','fold','accuracy','macro_f1']]
 delta=s.merge(combined,on=['model','fold'],suffixes=('','_combined'))
 delta['accuracy_difference_vs_combined']=delta.accuracy-delta.accuracy_combined
 delta['macro_f1_difference_vs_combined']=delta.macro_f1-delta.macro_f1_combined
 for name,frame in [('fold_scores',s),('predictions',p),('summary',summary),('paired_fold_deltas',delta),('reproduction_checks',pd.DataFrame(checks))]:frame.to_csv(out/(name+'.csv'),index=False)
 # Deterministic case sampling: two cases per outcome transition, prefer distinct true classes.
 base=p[(p.feature_set=='MFCC')&(p.model=='SVM_RBF')].set_index('filename')
 new=p[(p.feature_set=='Combined')&(p.model=='SVM_RBF')].set_index('filename').loc[base.index]
 cases=pd.DataFrame({'fold':base.fold,'true_class':base.true_class,'mfcc_prediction':base.prediction,'combined_prediction':new.prediction})
 b=base.prediction==base.true_class;n=new.prediction==new.true_class
 cases['transition']=np.select([~b & n,~b & ~n,b & ~n],['corrected','both_wrong','new_error'],default='both_correct')
 chosen=[]
 for transition in ['corrected','both_wrong','new_error']:
  eligible=cases[cases.transition==transition].sort_index();selected=[];seen=set()
  for filename,row in eligible.iterrows():
   if row.true_class not in seen:
    selected.append(filename);seen.add(row.true_class)
   if len(selected)==2:break
  if len(selected)<2:selected+= [x for x in eligible.index if x not in selected][:2-len(selected)]
  chosen.append(eligible.loc[selected])
 selected=pd.concat(chosen).reset_index();assert len(selected)==6
 selected['listening_notes']='';selected['background_noise']='';selected['possible_acoustic_similarity']=''
 selected.to_csv(out/'selected_audio_cases.csv',index=False)
 cases.transition.value_counts().rename_axis('transition').reset_index(name='count').to_csv(out/'case_counts.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(12,5))
 order=list(sets)
 for ax,metric in zip(axes,['accuracy','macro_f1']):
  for j,name in enumerate(estimators):
   v=summary[summary.model==name].set_index('feature_set').loc[order]
   ax.bar(np.arange(5)+(j-.5)*.36,v[metric+'_mean'],yerr=v[metric+'_sd'],width=.36,capsize=3,label=name)
  ax.set_xticks(range(5),['MFCC','Time + Spec','MFCC + Time','MFCC + Spec','Combined'],rotation=30,ha='right');ax.set_ylim(0,1);ax.set_title(metric+' (mean +/- fold SD)');ax.legend()
 fig.tight_layout();fig.savefig(out/'ablation_comparison.png',dpi=170);plt.close(fig)
 text='# Stage19: Group ablation\n\n'+summary.to_string(index=False)+'\n\n'
 text+='50 model fits, 4000 OOF predictions. All 2400 historical stage17 predictions match exactly.\n\n'
 text+='Fixed C=10/gamma=scale and 300 trees, seed=42. The SVM scaler is fitted only on training folds. '
 text+='gamma=scale and the Forest default feature subsampling adapt to feature dimensionality; this is a comparison of fixed learning recipes, not a pure causal removal effect.\n\n'
 text+='Same benchmark already inspected; comparisons are exploratory. Fold SD is not a confidence interval. No statistical-significance claim is made. '
 text+='Six SVM audio cases were selected by filename order, preferring distinct true classes within each transition. They are illustrative, not a random representative sample. '
 text+='No audio has been listened to in this stage. Acoustic explanations remain pending source-audio inspection.\n'
 (out/'stage19_report.md').write_text(text,encoding='utf-8')
 (out/'provenance.json').write_text(json.dumps({'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'features_sha256':hashlib.sha256((src/'features.csv').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf-8')
 print(summary.to_string(index=False));print('SUCCESS: Stage19 complete')
if __name__=='__main__':main()
