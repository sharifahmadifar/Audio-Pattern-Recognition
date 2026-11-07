"""Held-out permutation importance for the stage17 combined models."""
from pathlib import Path
import argparse, hashlib, json, platform
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=ap.parse_args(); root=args.root
    src=root/'outputs/stage17'; out=root/'outputs/stage18';out.mkdir(parents=True,exist_ok=True)
    (out/'stage18_report.md').unlink(missing_ok=True)
    df=pd.read_csv(src/'features.csv'); saved=pd.read_csv(src/'predictions.csv')
    cols=[c for c in df if c.startswith(('mfcc_','time_','spec_'))]
    assert len(df)==400 and df.filename.nunique()==400 and len(cols)==38
    assert df.category.nunique()==10 and pd.crosstab(df.category,df.fold).eq(8).all().all()
    X=df[cols].to_numpy(float);y=df.category.to_numpy();folds=df.fold.to_numpy()
    assert np.isfinite(X).all()
    groups={name:[i for i,c in enumerate(cols) if c.startswith(prefix)] for name,prefix in
            [('MFCC','mfcc_'),('Temporal','time_'),('Spectral','spec_')]}
    assert [len(v) for v in groups.values()]==[26,4,8]
    rows=[];checks=[]
    for model_name in ['SVM_RBF','Random_Forest']:
        for fold in range(1,6):
            train,test=folds!=fold,folds==fold
            model=(make_pipeline(StandardScaler(),SVC(C=10,gamma='scale',kernel='rbf')) if model_name=='SVM_RBF'
                   else RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=1))
            model.fit(X[train],y[train]);xt=X[test];yt=y[test];pred=model.predict(xt)
            ref=saved[(saved.feature_set=='Combined')&(saved.model==model_name)&(saved.fold==fold)].set_index('filename')
            assert len(ref)==80 and ref.index.is_unique
            assert set(ref.index)==set(df.loc[test,'filename'])
            ref=ref.loc[df.loc[test,'filename']]
            assert np.array_equal(ref.true_class.to_numpy(),yt)
            mismatches=int(np.sum(pred!=ref.prediction.to_numpy()))
            base=f1_score(yt,pred,average='macro',zero_division=0)
            checks.append(dict(model=model_name,fold=fold,mismatches=mismatches,accuracy=accuracy_score(yt,pred),macro_f1=base))
            pd.DataFrame(checks).to_csv(out/'reproduction_checks.csv',index=False)
            if mismatches:
                raise RuntimeError(f'{model_name} fold {fold}: {mismatches} predictions differ; stop before attributing importance to stage17 models.')
            # Same row permutation across columns within a group preserves within-group dependence.
            units=[('feature',c,[i]) for i,c in enumerate(cols)]+[('group',g,idx) for g,idx in groups.items()]
            for kind,name,indices in units:
                rng=np.random.default_rng(4200+fold)
                for repeat in range(5):
                    perm=rng.permutation(len(xt));xp=xt.copy()
                    xp[:,indices]=xt[perm][:,indices]
                    score=f1_score(yt,model.predict(xp),average='macro',zero_division=0)
                    rows.append(dict(model=model_name,fold=fold,kind=kind,name=name,repeat=repeat+1,
                                     baseline_macro_f1=base,permuted_macro_f1=score,importance=base-score))
            print(model_name,'fold',fold,'matched; importance complete',flush=True)
    raw=pd.DataFrame(rows);raw.to_csv(out/'permutation_repeats.csv',index=False)
    byfold=raw.groupby(['model','kind','name','fold'],as_index=False).importance.mean()
    byfold.to_csv(out/'fold_importance.csv',index=False)
    summary=byfold.groupby(['model','kind','name'],as_index=False).agg(
        importance_mean=('importance','mean'),importance_fold_sd=('importance','std'))
    summary.to_csv(out/'importance_summary.csv',index=False)
    lines=['# Stage 18: Combined-model explainability','',
           'All 800 combined-model predictions reproduced exactly from supplied stage17 features.',
           'Five official held-out folds; 5 permutations per feature/group per fold; scoring: macro-F1.',
           'Models and preprocessing match stage17. Scaler is fitted only on training rows.', '']
    for model in ['SVM_RBF','Random_Forest']:
        lines+=['## '+model,'']
        for kind in ['feature','group']:
            s=summary[(summary.model==model)&(summary.kind==kind)].sort_values('importance_mean',ascending=False)
            lines+=['### '+kind,'```',s.head(10).to_string(index=False),'```','']
            plot=s.head(12).sort_values('importance_mean')
            fig,ax=plt.subplots(figsize=(9,6 if kind=='feature' else 3))
            ax.barh(plot.name,plot.importance_mean,xerr=plot.importance_fold_sd,capsize=3,color='#246b8e')
            ax.axvline(0,color='black',lw=.6);ax.set_xlabel('Decrease in held-out macro-F1 (mean; error bars: fold SD)')
            ax.set_title(model+' / '+kind+' permutation importance');fig.tight_layout()
            fig.savefig(out/f'{model}_{kind}_importance.png',dpi=180);plt.close(fig)
    lines+=['## Interpretation and limitations','',
        'Importance measures model reliance under shuffling, not causal effects or retraining gains.',
        'Group shuffling preserves relationships within that group but disrupts relationships with other features.',
        'Correlated features can mask or redistribute importance. Feature/group importances are not additive.',
        'Negative values are retained. Fold SD is descriptive, not a confidence interval.',
        'This is exploratory analysis of an already inspected benchmark, not new external validation.',
        'Original audio extraction was not rerun here; the input is the user-supplied stage17 feature CSV.']
    (out/'stage18_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    provenance={'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,
        'pandas':pd.__version__,'permutations':5,'seed':'4200 + fold',
        'features_sha256':hashlib.sha256((src/'features.csv').read_bytes()).hexdigest(),
        'predictions_sha256':hashlib.sha256((src/'predictions.csv').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('SUCCESS: Stage18 complete:',out)

if __name__=='__main__': main()
