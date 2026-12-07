"""Synthetic regression tests. No DataSEC scores are inferred from these fixtures."""
import unittest,tempfile,sys,contextlib,io
from pathlib import Path
from argparse import Namespace
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import datasec_utils as d

class IntegrityTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.out=self.root/'outputs'
  (self.out/'results').mkdir(parents=True);(self.out/'metadata').mkdir();(self.out/'features').mkdir()
  self.m=pd.DataFrame([dict(clip_id=f'class{c}/clip{i}',category=f'class{c}',subclass='',fold=i%5+1,group=f'{c}-{i}') for c in range(22) for i in range(10)])
  self.f=self.m.copy()
  for i,col in enumerate(sorted(d.expected_feature_columns())): self.f[col]=float(i)
  self.pred=pd.concat([self.m.assign(model=name,true_class=self.m.category,prediction=self.m.category) for name in d.models()],ignore_index=True)
  self.scores=pd.DataFrame([dict(model=name,fold=f,accuracy=1.,macro_f1=1.,train_samples=176,test_samples=44) for name in d.models() for f in range(1,6)])
  self.summary=pd.DataFrame([dict(feature_set='combined',model=name,accuracy_mean=1.,accuracy_std=0.,macro_f1_mean=1.,macro_f1_std=0.) for name in d.models()])
  self.man=self.out/'metadata/datasec_manifest.csv';self.feat=self.out/'features/datasec_features.csv'
  self.m.to_csv(self.man,index=False);self.f.to_csv(self.feat,index=False)
  self.write()
  self.patches=[patch.object(d,'ROOT',self.root),patch.object(d,'OUT',self.out),patch.object(d,'MANIFEST',self.man),patch.object(d,'FEATURES',self.feat),patch.object(d,'load_manifest',lambda:self.m.copy()),patch.object(d,'load_features',lambda:self.f.copy())]
  for p in self.patches:p.start()
 def tearDown(self):
  for p in self.patches:p.stop()
  self.tmp.cleanup()
 def write(self):
  self.pred.to_csv(self.out/'results/classification_predictions.csv',index=False);self.scores.to_csv(self.out/'results/classification_fold_scores.csv',index=False);self.summary.to_csv(self.out/'results/classification_summary.csv',index=False)
  labels=sorted(self.m.category.unique())
  for name in d.models():pd.DataFrame(np.eye(22,dtype=int)*10,index=labels,columns=labels).to_csv(self.out/f'results/combined_{name}_confusion_matrix.csv')
 def audit(self):
  with contextlib.redirect_stdout(io.StringIO()):d.audit(Namespace())
 def test_subclass_count(self):
  frame=pd.DataFrame({'category':['A','A','A','B','B'],'subclass':['x','y','z','x','']})
  self.assertEqual(d.count_subclasses(frame),4)
 def test_valid_results(self):self.audit()
 def test_missing_model(self):
  self.pred=self.pred[self.pred.model.ne('MLP')];self.write()
  with self.assertRaises(ValueError):self.audit()
 def test_unknown_ids(self):
  self.pred.clip_id='unknown/'+self.pred.clip_id;self.write()
  with self.assertRaises(ValueError):self.audit()
 def test_mismatched_feature_fold(self):
  self.f.fold=6-self.f.fold
  with self.assertRaises(ValueError):self.audit()
 def test_modified_metrics(self):
  self.scores.loc[0,'accuracy']=.2;self.write()
  with self.assertRaises(ValueError):self.audit()
 def test_class_group_rejected(self):
  x=self.m.copy();x.fold=x.category.str.extract(r'(\d+)')[0].astype(int)%5+1;x.group=x.category
  with self.assertRaises(ValueError):d.validate_split(x)
 def test_cross_class_shared_source_rejected(self):
  x=self.m.copy();x.loc[0,'group']=x.loc[1,'group']
  with self.assertRaises(ValueError):d.validate_split(x)
 def test_stale_feature_path_is_rejected(self):
  self.m["relative_path"] = self.m.clip_id
  self.f["relative_path"] = "different.wav"
  with self.assertRaisesRegex(ValueError, "relative_path differs"):
   self.audit()

 def test_report_no_unexecuted_claim(self):
  sys.path.insert(0, str(ROOT / "report"))
  try:
   import build_latex
   with patch.object(build_latex, "OUT", self.out):
    results = build_latex.optional_results(self.summary.iloc[0], self.summary)
  finally:
   sys.path.pop(0)
  self.assertIn("has not been computed", results["IMPORTANCE"])
  self.assertEqual("", results["ABSTRACT_FINDINGS"])


class DuplicateTests(unittest.TestCase):
 setUp=IntegrityTests.setUp
 tearDown=IntegrityTests.tearDown
 write=IntegrityTests.write
 def duplicate_frame(self):
  frame=pd.DataFrame([dict(clip_id=f'class{c}/clip{i}',filename=f'src{c}_{i}_take.wav',category=f'class{c}',subclass='',audio_sha256=f'hash-{c}-{i}') for c in range(3) for i in range(50)])
  return frame
 def test_exact_duplicates_grouped(self):
  f=self.duplicate_frame();f.loc[1,'audio_sha256']=f.loc[0,'audio_sha256']
  m=d.assign_duplicate_safe_folds(f)
  self.assertEqual(len(m),len(f));self.assertEqual(m.loc[0,'fold'],m.loc[1,'fold'])
  self.assertEqual(m.attrs['split_method'],'StratifiedGroupKFold')
  self.assertTrue((self.out/'metadata/duplicate_audio_files.csv').exists())
 def test_hash_leak_rejected_even_with_wrong_group_ids(self):
  f=self.duplicate_frame();f.loc[1,'audio_sha256']=f.loc[0,'audio_sha256'];m=d.assign_duplicate_safe_folds(f)
  m.loc[1,'group']='separate';m.loc[1,'fold']=m.loc[0,'fold']%5+1
  with self.assertRaises(ValueError):d.validate_split(m)
 def test_conflicting_duplicate_labels_reported(self):
  f=self.duplicate_frame();f.loc[50,'audio_sha256']=f.loc[0,'audio_sha256']
  with self.assertRaisesRegex(ValueError,'conflicting top-level'):d.assign_duplicate_safe_folds(f)
  report=pd.read_csv(self.out/'metadata/duplicate_audio_files.csv');self.assertTrue(report.label_conflict.all())
 def test_source_and_hash_components_are_transitive(self):
  f=self.duplicate_frame();f.loc[1,'filename']=f.loc[0,'filename'];f.loc[2,'audio_sha256']=f.loc[1,'audio_sha256']
  m=d.assign_duplicate_safe_folds(f,r'^(src[0-9]+_[0-9]+)_take')
  self.assertEqual(m.loc[:2,'group'].nunique(),1);self.assertEqual(m.loc[:2,'fold'].nunique(),1)
 def test_unique_audio_keeps_stratified_split(self):
  m=d.assign_duplicate_safe_folds(self.duplicate_frame());self.assertEqual(m.attrs['split_method'],'StratifiedKFold')

if __name__=='__main__':unittest.main()
