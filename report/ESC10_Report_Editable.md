Environmental Sound Classification on ESC-10:<br/>Combining Cepstral, Temporal and Spectral Features

SHARIF AHMADIFAR<br/>Dipartimento di Informatica, Università degli Studi di Milano<br/>sharif.ahmadifar@studenti.unimi.it

<b>Abstract.</b> Environmental sound classification supports acoustic monitoring and assistive notification, but background noise and variable event timing make everyday sources difficult to distinguish. This study compares compact cepstral, temporal and spectral representations on 400 ESC-10 clips using the five official folds. Combining 26 MFCC statistics with 12 temporal/spectral descriptors raises RBF-SVM accuracy from 77.25% to 85.25% and Random Forest accuracy from 75.50% to 81.25%. Feature-group ablation, per-class metrics and permutation importance characterize this gain. Across 20 K-means seeds, mean adjusted Rand index increases from 0.2854 to 0.3704 and normalized mutual information from 0.4762 to 0.5379; combined features score higher on both measures at every tested seed. The CPU-oriented pipeline links classification performance to inspectable descriptors and reproducible outputs.

<b>Keywords:</b> environmental audio; ESC-10; MFCC; SVM; clustering; explainability.

1. Introduction and related work

Everyday sound recognition can support searchable audio archives, monitoring and assistive systems. A practical difficulty is that distinct sources may share broadband energy or short transients. We ask whether adding amplitude and spectral-shape statistics improves an MFCC classifier while keeping the representation compact and inspectable.

Piczak introduced ESC and a handcrafted MFCC/ZCR baseline [1,2]; a subsequent CNN used segmented spectrograms [3]. More recent approaches learn transferable representations: PANNs pretrains convolutional audio networks on AudioSet [7], AST applies attention to spectrogram patches [8], and BEATs uses acoustic tokenizers for iterative self-supervised pretraining [9]. We choose fixed descriptors and CPU classifiers to inspect feature contributions without training or adapting a large pretrained model. Our controlled comparison uses identical folds and learning recipes.

2. Dataset and feature extraction

ESC-10 has 400 five-second clips in ten balanced classes [1,2]. We retain the five official folds: each test fold contains 80 clips (eight per class), with 320 for training. Input checks cover unique filenames, class balance and separation of source recordings across folds. Audio is loaded directly with librosa as mono at 22,050 Hz.

Analysis uses a 2,048-sample FFT, 512-sample hop and 40 Mel bands. Thirteen MFCC coefficients, including coefficient zero, yield 26 time-mean/standard-deviation features. RMS and zero-crossing rate yield four temporal features; centroid, bandwidth, 85% rolloff and flatness yield eight spectral features. The full vector has 38 dimensions. Population standard deviations are used. No extra amplitude normalization, trimming or augmentation is introduced. Feature extraction is per recording and requires no dataset-wide fitting.

Figure 1. Separate unsupervised and supervised branches. PCA coordinates never enter the classifiers.


--- PAGE ---

3. Supervised protocol and classification results

An RBF-SVM [4] uses C=10 and gamma=scale in a StandardScaler pipeline fitted only to each training fold. Random Forest [5] uses 300 trees and random_state=42 without scaling. Models use fixed settings across representations. No hyperparameter search is performed. Accuracy and macro-F1 are averaged across the five held-out folds; SD is the sample standard deviation of fold scores.

Features | Model | Accuracy (%) ± SD | Macro-F1 ± SD
MFCC | SVM | 77.25 ± 7.09 | 0.7699 ± 0.0743
MFCC | Forest | 75.50 ± 3.91 | 0.7513 ± 0.0400
Temporal Spectral | SVM | 71.50 ± 6.58 | 0.7101 ± 0.0669
Temporal Spectral | Forest | 72.50 ± 6.06 | 0.7220 ± 0.0597
Combined | SVM | 85.25 ± 3.69 | 0.8500 ± 0.0387
Combined | Forest | 81.25 ± 4.05 | 0.8093 ± 0.0428

Table 1. Official five-fold evaluation of the three main representations.

The combined SVM labels 341/400 clips correctly versus 309/400 for MFCC, improving in all five folds. Forest rises from 302 to 325 correct: four folds improve and one worsens (fold 3: 62 to 61). Piczak reports 72.7% ESC-10 Forest accuracy [1, Section 3.2], versus our 75.50% with MFCC and 81.25% with combined features; differing extraction and model settings make this a contextual comparison, not a controlled replication.

Figure 2. Combined-SVM out-of-fold confusion matrix. Rows are true classes; each contains 40 clips.

Class | Precision | Recall | F1 | Support
chainsaw | 0.821 | 0.800 | 0.810 | 40
clock tick | 0.767 | 0.825 | 0.795 | 40
crackling fire | 0.895 | 0.850 | 0.872 | 40
crying baby | 0.895 | 0.850 | 0.872 | 40
dog | 0.878 | 0.900 | 0.889 | 40
helicopter | 0.861 | 0.775 | 0.816 | 40
rain | 0.825 | 0.825 | 0.825 | 40
rooster | 0.921 | 0.875 | 0.897 | 40
sea waves | 0.814 | 0.875 | 0.843 | 40
sneezing | 0.864 | 0.950 | 0.905 | 40

Table 2. Per-class scores pooled over the 400 held-out predictions; these F1 values are distinct from mean fold F1.

The largest directional errors are helicopter to chainsaw (5); chainsaw to sea waves, helicopter to rain, rain to sea waves, and clock tick to crackling fire and back each occur four times. The symmetric clock/fire errors echo cluster 0 (16 clock ticks, 25 crackling fires; Table 4). Paired SVM predictions give 47 corrections and 15 new errors; continuity-corrected McNemar χ²=15.50 gives nominal p&lt;0.001 (also p&lt;0.001 for the exact two-sided binomial test).


--- PAGE ---

4. Clustering in cepstral and combined feature spaces

K-means uses each full standardized feature space: 400 clips, k=10, k-means++ initialization, n_init=10, Lloyd updates and seeds 0-19. ARI is chance-adjusted partition agreement; NMI uses arithmetic normalization. Labels enter evaluation only. PCA uses full SVD for display; plots and contingency counts retain seed 42.

Representation | Dimensions | ARI: mean ± SD | NMI: mean ± SD
MFCC | 26 | 0.2854 ± 0.0200 | 0.4762 ± 0.0147
Combined | 38 | 0.3704 ± 0.0236 | 0.5379 ± 0.0131

Table 3. Twenty seeds per space; sample SD across seeds. Combined ARI and NMI are higher in all 20/20 paired runs; variation describes initialization sensitivity on this fixed dataset.

Figure 3. MFCC PCA: clusters (left), true classes (right); identical coordinates, seed-42 clustering.

Figure 4. Combined PCA, seed 42. Cluster IDs/colors do not identify classes or align across representations.

Cluster | CS | CT | CF | CB | DG | HC | RN | RO | SW | SN
0 | 0 | 16 | 25 | 0 | 2 | 0 | 0 | 0 | 0 | 1
1 | 1 | 12 | 2 | 13 | 1 | 0 | 0 | 1 | 0 | 10
2 | 10 | 2 | 2 | 0 | 0 | 34 | 5 | 0 | 2 | 0
3 | 0 | 1 | 0 | 22 | 1 | 0 | 0 | 3 | 0 | 0
4 | 10 | 4 | 9 | 0 | 0 | 4 | 27 | 0 | 1 | 0
5 | 0 | 2 | 0 | 4 | 26 | 0 | 0 | 2 | 0 | 0
6 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 11 | 0 | 0
7 | 19 | 2 | 0 | 0 | 0 | 0 | 8 | 0 | 36 | 0
8 | 0 | 0 | 2 | 1 | 10 | 2 | 0 | 3 | 1 | 29
9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 | 0

Table 4. Combined cluster/class contingency counts (total 400). CS: chainsaw; CT: clock tick; CF: crackling fire; CB: crying baby; DG: dog; HC: helicopter; RN: rain; RO: rooster; SW: sea waves; SN: sneezing.

Cluster 7 mixes 36 sea-wave, 19 chainsaw and 8 rain clips; cluster 2 mixes 34 helicopter and 10 chainsaw clips, echoing supervised confusions. Two PCs retain 54.63% (MFCC) and 47.95% (combined) of variance; clustering uses all dimensions.


--- PAGE ---

5. Feature-group ablation and model explainability

Group ablation retrains each model with fixed learning recipes; gamma=scale and Forest feature subsampling adapt to dimensionality.

Features | Dimensions | SVM accuracy | Forest accuracy
MFCC | 26 | 77.25% | 75.50%
MFCC + temporal | 30 | 81.75% | 81.25%
MFCC + spectral | 34 | 81.00% | 78.25%
Combined | 38 | 85.25% | 81.25%
Combined without RMS | 36 | 81.00% | 78.00%

Table 5. Post-hoc group/RMS ablation; temporal/spectral-only results appear in Table 1.

Both added groups help SVM. Forest ties at 81.25% with 30 and 38 features; fold F1 slightly favors 30 (0.8115 versus 0.8093). Removing RMS mean and SD lowers SVM to 81.00% and Forest to 78.00%, still above MFCC alone; energy information remains in other descriptors, including c0.

Held-out permutation importance [6] is the macro-F1 decrease after shuffling a test feature without retraining. Five repeats are averaged within each fold, then across the five folds. Figure 5 ranks each model separately; Table 6 compares the same five features.

Figure 5. Ten leading individual features for each combined model. Horizontal scales differ; bars are mean F1 decreases. Full rankings and fold SDs are supplied in the archive.

Feature | SVM F1 decrease | Forest F1 decrease
MFCC c0 mean | 0.0573 | 0.0056
RMS standard deviation | 0.0569 | 0.0365
MFCC c1 mean | 0.0554 | 0.0021
RMS mean | 0.0539 | 0.0116
Spectral rolloff mean | 0.0466 | -0.0001

Table 6. Five leading SVM features with the matching Forest values, including the small negative rolloff estimate.

SVM ranks MFCC c0 mean and RMS SD highest; both are sensitive to signal level. With the orthonormal DCT used here, c0 is proportional to the sum of log-Mel band energies [10], rather than being identical to RMS. RMS SD leads Forest; its small negative rolloff estimate means that shuffling slightly increased mean F1.

In ESC, shorter events were padded with silence [1]. For 400 clips, our silence proxy is the fraction of fully contained 2,048-sample RMS frames (hop 512) below −40 dB relative to each clip's peak frame RMS. Pooled correlations with RMS SD are r=0.345 and ρ=0.484 (Table 7). The pooled association is not a uniform within-class pattern. Sensitivity at −30/−50 dB gives similar pooled values (README).

Class differences dominate: mean low-energy fractions are 73.2% for sneezing, 53.5% for rooster and 0% for rain; Pearson r becomes −0.012 after centering both variables within class. Crackling fire has r=0.463 but ρ=0.017, illustrating sensitivity to the association measure.


--- PAGE ---

Class | Clips | Low-energy frames (%) | Pearson r | Spearman ρ
All classes | 400 | 19.09 | 0.345 | 0.484
chainsaw | 40 | 1.92 | 0.312 | 0.376
clock tick | 40 | 13.73 | 0.104 | 0.054
crackling fire | 40 | 2.55 | 0.463 | 0.017
crying baby | 40 | 8.79 | 0.185 | 0.250
dog | 40 | 33.16 | −0.159 | −0.076
helicopter | 40 | 2.97 | 0.065 | 0.126
rain | 40 | 0.00 | Undefined | Undefined
rooster | 40 | 53.47 | −0.118 | −0.185
sea waves | 40 | 1.11 | 0.155 | 0.115
sneezing | 40 | 73.17 | 0.058 | 0.065

Table 7. Silence-proxy/RMS-SD associations at −40 dB; frame percentages are means over clips. Rain correlations are undefined because every rain clip has zero frames below the threshold.

Shared-permutation group F1 decreases for MFCC/temporal/spectral features are 0.6244/0.1466/0.2040 (SVM) and 0.5302/0.0983/0.1727 (Forest). MFCCs retain the strongest grouped reliance; group sizes are 26/4/8.

6. Limitations

These post-hoc analyses of a small benchmark do not establish generalization to independent recordings. McNemar p-values are nominal because fold training sets overlap and comparisons followed inspection; fold SDs are descriptive. Permutation importance is noncausal: correlated inputs can mask effects, shuffling can create unrealistic inputs, and unequal-size group importances are not additive. Ablation compares dimension-dependent learning recipes; mean/SD pooling omits event order. The 20-seed study measures initialization sensitivity, not sampling uncertainty or robustness to scaling and k. Low-energy frames mix padding with natural pauses; their correlations do not establish a padding effect on importance, motivating controlled gain/noise/padding tests.

<b>Reproducibility.</b> The archive supplies features, predictions, permutation and clustering records, scripts and report source. The README records commands, environments, verification counts and six supplementary audio examples; waveform extraction requires official ESC audio and metadata [2].

7. Conclusion

Combining 38 cepstral, temporal and spectral statistics raises SVM accuracy from 77.25% to 85.25% on ESC-10 and increases mean clustering ARI from 0.2854 to 0.3704 across 20 seeds. MFCC c0 and RMS variability highlight signal-level sensitivity, while grouped importance confirms strong cepstral reliance. The pooled silence-proxy/RMS-SD association largely reflects class composition. Removing both RMS features lowers SVM accuracy by 4.25 percentage points to 81.00%, remaining above MFCC alone. Controlled gain/padding tests and evaluation on independent recordings remain future work.

References

[1] K. J. Piczak, “ESC: Dataset for Environmental Sound Classification,” ACM Multimedia, pp. 1015-1018, 2015. doi:10.1145/2733373.2806390.

[2] K. J. Piczak, ESC-50: dataset, metadata and licenses. github.com/karolpiczak/ESC-50 (accessed November 4, 2026).

[3] K. J. Piczak, “Environmental Sound Classification with Convolutional Neural Networks,” IEEE MLSP, 2015. karolpiczak.com/papers/Piczak2015-ESC-ConvNet.pdf.

[4] C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, vol. 20, pp. 273-297, 1995. doi:10.1007/BF00994018.

[5] L. Breiman, “Random forests,” Machine Learning, vol. 45, pp. 5-32, 2001. doi:10.1023/A:1010933404324.

[6] scikit-learn Developers, “Permutation feature importance,” User Guide. scikit-learn.org/stable/modules/permutation_importance.html (accessed October 29, 2026).

[7] Q. Kong et al., “PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition,” IEEE/ACM TASLP, vol. 28, pp. 2880-2894, 2020. doi:10.1109/TASLP.2020.3030497.

[8] Y. Gong, Y.-A. Chung and J. Glass, “AST: Audio Spectrogram Transformer,” Interspeech, 2021. doi:10.21437/Interspeech.2021-698.

[9] S. Chen et al., “BEATs: Audio Pre-Training with Acoustic Tokenizers,” arXiv:2212.09058, 2022. arxiv.org/abs/2212.09058.

[10] librosa Developers, “librosa.feature.mfcc,” v0.11.0 documentation. librosa.org/doc/0.11.0/generated/librosa.feature.mfcc.html (accessed November 4, 2026).
