"""Build the five-page report from archived results and report_analysis outputs."""
from pathlib import Path
import json
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from reportlab.lib.enums import TA_CENTER
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;A=ROOT/'outputs/report_analysis'
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
for family, names in [('Serif',['Times-Roman','Times-Bold','Times-Italic','Times-BoldItalic']),('Sans',['Helvetica','Helvetica-Bold','Helvetica-Oblique','Helvetica-BoldOblique'])]:
 for style, name in zip(['Regular','Bold','Italic','BoldItalic'],names):
  pdfmetrics.registerFont(TTFont(name,str(HERE/'fonts'/f'Liberation{family}-{style}.ttf')))
pdfmetrics.registerFontFamily('Times-Roman',normal='Times-Roman',bold='Times-Bold',italic='Times-Italic',boldItalic='Times-BoldItalic')
pdfmetrics.registerFontFamily('Helvetica',normal='Helvetica',bold='Helvetica-Bold',italic='Helvetica-Oblique',boldItalic='Helvetica-BoldOblique')
scores=pd.read_csv(ROOT/'outputs/stage17/summary.csv');cl=pd.read_csv(A/'clustering_stability.csv');pc=pd.read_csv(A/'per_class_metrics.csv');imp=pd.read_csv(A/'importance_table.csv');mc=json.loads((A/'mcnemar.json').read_text())
cs=cl.set_index('representation');audit=json.loads((A/'consistency_audit.json').read_text())
silence=pd.read_csv(ROOT/'outputs/silence_analysis/correlations.csv')
silence_primary=silence[silence.threshold_db.eq(-40)]
silence_all=silence_primary[silence_primary.scope.eq('ALL')].iloc[0]
silence_classes=silence_primary[~silence_primary.scope.eq('ALL')]
rms_ablation=pd.read_csv(ROOT/'outputs/rms_diagnostics/summary.csv')
class_covariance=pd.read_csv(ROOT/'outputs/rms_diagnostics/class_covariance.csv')
centered_r=class_covariance[class_covariance.threshold_db.eq(-40)].iloc[0].pearson_after_class_centering
def signed_number(value, digits=3):return f'{value:.{digits}f}'.replace('-', '−')
S=getSampleStyleSheet()
for name,font,size,lead in [('Body','Times-Roman',10.2,13),('Head','Helvetica-Bold',12,15),('Cap','Times-Italic',8.5,10.5),('Cell','Times-Roman',8.7,10.2),('Ref','Times-Roman',8.5,10.5)]:
 S.add(ParagraphStyle(name=name,fontName=font,fontSize=size,leading=lead,spaceAfter=6,textColor=colors.HexColor('#162a35') if name=='Head' else colors.black))
S.add(ParagraphStyle(name='TitleX',fontName='Helvetica-Bold',fontSize=17,leading=20,alignment=TA_CENTER,spaceAfter=10));S.add(ParagraphStyle(name='AuthorX',fontName='Helvetica',fontSize=9.5,leading=13,alignment=TA_CENTER,spaceAfter=10))
S['Cell'].spaceAfter=0
story=[];source=[]
def p(t,sty='Body'):story.append(Paragraph(t,S[sty]));source.append(t+'\n')
def h(t):p(t,'Head')
def table(rows,widths,add=True):
 t=Table([[Paragraph(str(x),S['Cell']) for x in row] for row in rows],colWidths=widths,hAlign='CENTER')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6eef2')),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#183f56')),('LINEBELOW',(0,-1),(-1,-1),.5,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2)]))
 source.append('\n'.join(' | '.join(str(x) for x in r) for r in rows)+'\n')
 if add:story.extend([t,Spacer(1,6)])
 return t
def image(path,w,h,cap):story.append(Image(str(path),width=w,height=h));p(cap,'Cap')
def page():story.append(PageBreak());source.append('\n--- PAGE ---\n')
p('Environmental Sound Classification on ESC-10:<br/>Combining Cepstral, Temporal and Spectral Features','TitleX')
p('SHARIF AHMADIFAR<br/>Dipartimento di Informatica, Università degli Studi di Milano<br/>sharif.ahmadifar@studenti.unimi.it','AuthorX')
abstract=f"Environmental sound classification supports acoustic monitoring and assistive notification, but background noise and variable event timing make everyday sources difficult to distinguish. This study compares compact cepstral, temporal and spectral representations on 400 ESC-10 clips using the five official folds. Combining 26 MFCC statistics with 12 temporal/spectral descriptors raises RBF-SVM accuracy from 77.25% to 85.25% and Random Forest accuracy from 75.50% to 81.25%. Feature-group ablation, per-class metrics and permutation importance characterize this gain. Across 20 K-means seeds, mean adjusted Rand index increases from {cs.loc['MFCC','ARI_mean']:.4f} to {cs.loc['Combined','ARI_mean']:.4f} and normalized mutual information from {cs.loc['MFCC','NMI_mean']:.4f} to {cs.loc['Combined','NMI_mean']:.4f}; combined features score higher on both measures at every tested seed. The CPU-oriented pipeline links classification performance to inspectable descriptors and reproducible outputs."
assert len(abstract.split())<150
p('<b>Abstract.</b> '+abstract);p('<b>Keywords:</b> environmental audio; ESC-10; MFCC; SVM; clustering; explainability.','Cap')
h('1. Introduction and related work')
p('Everyday sound recognition can support searchable audio archives, monitoring and assistive systems. A practical difficulty is that distinct sources may share broadband energy or short transients. We ask whether adding amplitude and spectral-shape statistics improves an MFCC classifier while keeping the representation compact and inspectable.')
p('Piczak introduced ESC and a handcrafted MFCC/ZCR baseline [1,2]; a subsequent CNN used segmented spectrograms [3]. More recent approaches learn transferable representations: PANNs pretrains convolutional audio networks on AudioSet [7], AST applies attention to spectrogram patches [8], and BEATs uses acoustic tokenizers for iterative self-supervised pretraining [9]. We choose fixed descriptors and CPU classifiers to inspect feature contributions without training or adapting a large pretrained model. Our controlled comparison uses identical folds and learning recipes.')
h('2. Dataset and feature extraction')
p('ESC-10 has 400 five-second clips in ten balanced classes [1,2]. We retain the five official folds: each test fold contains 80 clips (eight per class), with 320 for training. Input checks cover unique filenames, class balance and separation of source recordings across folds. Audio is loaded directly with librosa as mono at 22,050 Hz.')
p('Analysis uses a 2,048-sample FFT, 512-sample hop and 40 Mel bands. Thirteen MFCC coefficients, including coefficient zero, yield 26 time-mean/standard-deviation features. RMS and zero-crossing rate yield four temporal features; centroid, bandwidth, 85% rolloff and flatness yield eight spectral features. The full vector has 38 dimensions. Population standard deviations are used. No extra amplitude normalization, trimming or augmentation is introduced. Feature extraction is per recording and requires no dataset-wide fitting.')
d=Drawing(495,120)
def box(x,y,w,h,title,sub):
 d.add(Rect(x,y,w,h,strokeColor=colors.HexColor('#326079'),fillColor=colors.HexColor('#edf3f7'),radius=3));d.add(String(x+w/2,y+h-15,title,textAnchor='middle',fontName='Helvetica-Bold',fontSize=8.5));d.add(String(x+w/2,y+10,sub,textAnchor='middle',fontName='Helvetica',fontSize=7.8))
box(105,78,285,38,'ESC-10 audio + official fold metadata','Per-recording MFCC / temporal / spectral extraction')
box(0,4,235,49,'Exploratory branch','Full-data scaling > K-means; PCA for display')
box(260,4,235,49,'Supervised branch','Train-only scaling (SVM) > fit > held-out test')
d.add(Line(247,78,247,65));d.add(Line(117,65,377,65))
for x in [117,377]:d.add(Line(x,65,x,53));d.add(Polygon([x,53,x-3,59,x+3,59],fillColor=colors.HexColor('#326079'),strokeColor=None))
story.append(d);p('Figure 1. Separate unsupervised and supervised branches. PCA coordinates never enter the classifiers.','Cap')
page()
h('3. Supervised protocol and classification results')
p('An RBF-SVM [4] uses C=10 and gamma=scale in a StandardScaler pipeline fitted only to each training fold. Random Forest [5] uses 300 trees and random_state=42 without scaling. Models use fixed settings across representations. No hyperparameter search is performed. Accuracy and macro-F1 are averaged across the five held-out folds; SD is the sample standard deviation of fold scores.')
rows=[['Features','Model','Accuracy (%) ± SD','Macro-F1 ± SD']]
for fs in ['MFCC','Temporal_Spectral','Combined']:
 for model in ['SVM_RBF','Random_Forest']:
  r=scores[(scores.feature_set==fs)&(scores.model==model)].iloc[0];rows.append([fs.replace('_',' '),'SVM' if model=='SVM_RBF' else 'Forest',f'{100*r.accuracy_mean:.2f} ± {100*r.accuracy_std:.2f}',f'{r.macro_f1_mean:.4f} ± {r.macro_f1_std:.4f}'])
table(rows,[133,67,145,150]);p('Table 1. Official five-fold evaluation of the three main representations.','Cap')
p('The combined SVM labels 341/400 clips correctly versus 309/400 for MFCC, improving in all five folds. Forest rises from 302 to 325 correct: four folds improve and one worsens (fold 3: 62 to 61). Piczak reports 72.7% ESC-10 Forest accuracy [1, Section 3.2], versus our 75.50% with MFCC and 81.25% with combined features; differing extraction and model settings make this a contextual comparison, not a controlled replication.')
image(HERE/'figures/combined_confusion.png',300,196,'Figure 2. Combined-SVM out-of-fold confusion matrix. Rows are true classes; each contains 40 clips.')
rows=[['Class','Precision','Recall','F1','Support']]
for r in pc.itertuples(index=False,name=None):rows.append([r[0].replace('_',' '),f'{r[1]:.3f}',f'{r[2]:.3f}',f'{r[3]:.3f}',int(r[4])])
table(rows,[155,85,85,85,85]);p('Table 2. Per-class scores pooled over the 400 held-out predictions; these F1 values are distinct from mean fold F1.','Cap')
p('The largest directional errors are helicopter to chainsaw (5); chainsaw to sea waves, helicopter to rain, rain to sea waves, and clock tick to crackling fire and back each occur four times. The symmetric clock/fire errors echo cluster 0 (16 clock ticks, 25 crackling fires; Table 4). Paired SVM predictions give 47 corrections and 15 new errors; continuity-corrected McNemar χ²=15.50 gives nominal p&lt;0.001 (also p&lt;0.001 for the exact two-sided binomial test).')
page()
h('4. Clustering in cepstral and combined feature spaces')
p('K-means uses each full standardized feature space: 400 clips, k=10, k-means++ initialization, n_init=10, Lloyd updates and seeds 0-19. ARI is chance-adjusted partition agreement; NMI uses arithmetic normalization. Labels enter evaluation only. PCA uses full SVD for display; plots and contingency counts retain seed 42.')
table([['Representation','Dimensions','ARI: mean ± SD','NMI: mean ± SD']]+[[r.representation,int(r.n_features),f'{r.ARI_mean:.4f} ± {r.ARI_sd:.4f}',f'{r.NMI_mean:.4f} ± {r.NMI_sd:.4f}'] for r in cl.itertuples()],[135,70,145,145])
p(f"Table 3. Twenty seeds per space; sample SD across seeds. Combined ARI and NMI are higher in all {audit['combined_ARI_higher_seeds']}/20 paired runs; variation describes initialization sensitivity on this fixed dataset.",'Cap')
image(A/'MFCC_PCA_panels.png',495,160.875,'Figure 3. MFCC PCA: clusters (left), true classes (right); identical coordinates, seed-42 clustering.')
image(A/'Combined_PCA_panels.png',495,160.875,'Figure 4. Combined PCA, seed 42. Cluster IDs/colors do not identify classes or align across representations.')
ct=pd.read_csv(A/'Combined_contingency.csv');codes=['CS','CT','CF','CB','DG','HC','RN','RO','SW','SN']
table([['Cluster']+codes]+[[int(v) for v in row] for row in ct.to_numpy()], [55]+[44]*10)
p('Table 4. Combined cluster/class contingency counts (total 400). CS: chainsaw; CT: clock tick; CF: crackling fire; CB: crying baby; DG: dog; HC: helicopter; RN: rain; RO: rooster; SW: sea waves; SN: sneezing.','Cap')
p('Cluster 7 mixes 36 sea-wave, 19 chainsaw and 8 rain clips; cluster 2 mixes 34 helicopter and 10 chainsaw clips, echoing supervised confusions. Two PCs retain 54.63% (MFCC) and 47.95% (combined) of variance; clustering uses all dimensions.')
page()
h('5. Feature-group ablation and model explainability')
p('Group ablation retrains each model with fixed learning recipes; gamma=scale and Forest feature subsampling adapt to dimensionality.')
ab=pd.read_csv(ROOT/'outputs/stage19/summary.csv');rows=[['Features','Dimensions','SVM accuracy','Forest accuracy']]
for fs,lab,n in [('MFCC','MFCC',26),('MFCC_Temporal','MFCC + temporal',30),('MFCC_Spectral','MFCC + spectral',34),('Combined','Combined',38)]:
 rows.append([lab,n]+[f"{100*ab[(ab.feature_set==fs)&(ab.model==m)].iloc[0].accuracy_mean:.2f}%" for m in ['SVM_RBF','Random_Forest']])
rows.append(['Combined without RMS',36]+[f"{100*rms_ablation[(rms_ablation.feature_set=='Combined_no_RMS')&(rms_ablation.model==m)].iloc[0].accuracy_mean:.2f}%" for m in ['SVM_RBF','Random_Forest']])
table(rows,[180,75,120,120]);p('Table 5. Post-hoc group/RMS ablation; temporal/spectral-only results appear in Table 1.','Cap')
p('Both added groups help SVM. Forest ties at 81.25% with 30 and 38 features; fold F1 slightly favors 30 (0.8115 versus 0.8093). Removing RMS mean and SD lowers SVM to 81.00% and Forest to 78.00%, still above MFCC alone; energy information remains in other descriptors, including c0.')
p('Held-out permutation importance [6] is the macro-F1 decrease after shuffling a test feature without retraining. Five repeats are averaged within each fold, then across the five folds. Figure 5 ranks each model separately; Table 6 compares the same five features.')
image(A/'top10_importance.png',495,180.675,'Figure 5. Ten leading individual features for each combined model. Horizontal scales differ; bars are mean F1 decreases. Full rankings and fold SDs are supplied in the archive.')
labels=['MFCC c0 mean','RMS standard deviation','MFCC c1 mean','RMS mean','Spectral rolloff mean'];rows=[['Feature','SVM F1 decrease','Forest F1 decrease']]
for label,(_,r) in zip(labels,imp.iterrows()):rows.append([label,f'{r.SVM_RBF:.4f}',f'{r.Random_Forest:.4f}'])
table(rows,[235,130,130]);p('Table 6. Five leading SVM features with the matching Forest values, including the small negative rolloff estimate.','Cap')
p('SVM ranks MFCC c0 mean and RMS SD highest; both are sensitive to signal level. With the orthonormal DCT used here, c0 is proportional to the sum of log-Mel band energies [10], rather than being identical to RMS. RMS SD leads Forest; its small negative rolloff estimate means that shuffling slightly increased mean F1.')
p(f"In ESC, shorter events were padded with silence [1]. For 400 clips, our silence proxy is the fraction of fully contained 2,048-sample RMS frames (hop 512) below −40 dB relative to each clip's peak frame RMS. Pooled correlations with RMS SD are r={silence_all.pearson_r:.3f} and ρ={silence_all.spearman_rho:.3f} (Table 7). The pooled association is not a uniform within-class pattern. Sensitivity at −30/−50 dB gives similar pooled values (README).")
p(f"Class differences dominate: mean low-energy fractions are 73.2% for sneezing, 53.5% for rooster and 0% for rain; Pearson r becomes {signed_number(centered_r)} after centering both variables within class. Crackling fire has r=0.463 but ρ=0.017, illustrating sensitivity to the association measure.")
page()
rows=[['Class','Clips','Low-energy frames (%)','Pearson r','Spearman ρ']]
for r in silence_primary.itertuples():
 rows.append(['All classes' if r.scope=='ALL' else r.scope.replace('_',' '),int(r.n),f'{100*r.mean_silent_fraction:.2f}',signed_number(r.pearson_r) if pd.notna(r.pearson_r) else 'Undefined',signed_number(r.spearman_rho) if pd.notna(r.spearman_rho) else 'Undefined'])
table(rows,[135,45,135,90,90]);p('Table 7. Silence-proxy/RMS-SD associations at −40 dB; frame percentages are means over clips. Rain correlations are undefined because every rain clip has zero frames below the threshold.','Cap')
p('Shared-permutation group F1 decreases for MFCC/temporal/spectral features are 0.6244/0.1466/0.2040 (SVM) and 0.5302/0.0983/0.1727 (Forest). MFCCs retain the strongest grouped reliance; group sizes are 26/4/8.')
h('6. Limitations')
p('These post-hoc analyses of a small benchmark do not establish generalization to independent recordings. McNemar p-values are nominal because fold training sets overlap and comparisons followed inspection; fold SDs are descriptive. Permutation importance is noncausal: correlated inputs can mask effects, shuffling can create unrealistic inputs, and unequal-size group importances are not additive. Ablation compares dimension-dependent learning recipes; mean/SD pooling omits event order. The 20-seed study measures initialization sensitivity, not sampling uncertainty or robustness to scaling and k. Low-energy frames mix padding with natural pauses; their correlations do not establish a padding effect on importance, motivating controlled gain/noise/padding tests.')
p('<b>Reproducibility.</b> The archive supplies features, predictions, permutation and clustering records, scripts and report source. The README records commands, environments, verification counts and six supplementary audio examples; waveform extraction requires official ESC audio and metadata [2].')
h('7. Conclusion')
p(f"Combining 38 cepstral, temporal and spectral statistics raises SVM accuracy from 77.25% to 85.25% on ESC-10 and increases mean clustering ARI from {cs.loc['MFCC','ARI_mean']:.4f} to {cs.loc['Combined','ARI_mean']:.4f} across 20 seeds. MFCC c0 and RMS variability highlight signal-level sensitivity, while grouped importance confirms strong cepstral reliance. The pooled silence-proxy/RMS-SD association largely reflects class composition. Removing both RMS features lowers SVM accuracy by 4.25 percentage points to 81.00%, remaining above MFCC alone. Controlled gain/padding tests and evaluation on independent recordings remain future work.")
h('References')
refs=[
'[1] K. J. Piczak, “ESC: Dataset for Environmental Sound Classification,” ACM Multimedia, pp. 1015-1018, 2015. doi:10.1145/2733373.2806390.',
'[2] K. J. Piczak, ESC-50: dataset, metadata and licenses. github.com/karolpiczak/ESC-50 (accessed November 4, 2026).',
'[3] K. J. Piczak, “Environmental Sound Classification with Convolutional Neural Networks,” IEEE MLSP, 2015. karolpiczak.com/papers/Piczak2015-ESC-ConvNet.pdf.',
'[4] C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, vol. 20, pp. 273-297, 1995. doi:10.1007/BF00994018.',
'[5] L. Breiman, “Random forests,” Machine Learning, vol. 45, pp. 5-32, 2001. doi:10.1023/A:1010933404324.',
'[6] scikit-learn Developers, “Permutation feature importance,” User Guide. scikit-learn.org/stable/modules/permutation_importance.html (accessed October 29, 2026).',
'[7] Q. Kong et al., “PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition,” IEEE/ACM TASLP, vol. 28, pp. 2880-2894, 2020. doi:10.1109/TASLP.2020.3030497.',
'[8] Y. Gong, Y.-A. Chung and J. Glass, “AST: Audio Spectrogram Transformer,” Interspeech, 2021. doi:10.21437/Interspeech.2021-698.',
'[9] S. Chen et al., “BEATs: Audio Pre-Training with Acoustic Tokenizers,” arXiv:2212.09058, 2022. arxiv.org/abs/2212.09058.',
'[10] librosa Developers, “librosa.feature.mfcc,” v0.11.0 documentation. librosa.org/doc/0.11.0/generated/librosa.feature.mfcc.html (accessed November 4, 2026).'
]
for ref in refs:p(ref,'Ref')
def footer(c,doc):
 c.setStrokeColor(colors.HexColor('#b8cbd6'));c.line(45,37,550,37);c.setFont('Helvetica',8);c.drawString(45,25,'Audio Pattern Recognition | SHARIF AHMADIFAR');c.drawRightString(550,25,str(doc.page))
doc=SimpleDocTemplate(str(HERE/'ESC10_Report_Sharif_Ahmadifar.pdf'),pagesize=(595.28,841.89),leftMargin=45,rightMargin=45,topMargin=35,bottomMargin=48,title='Environmental Sound Classification on ESC-10',author='SHARIF AHMADIFAR')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
(HERE/'ESC10_Report_Editable.md').write_text('\n'.join(source),encoding='utf-8')
print('Abstract words:',len(abstract.split()))
