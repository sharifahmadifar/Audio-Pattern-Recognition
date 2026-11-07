# ESC-10 submission - Sharif Ahmadifar

Current report: report/ESC10_Report_Sharif_Ahmadifar.pdf (5 pages).
Affiliation: Dipartimento di Informatica, Università degli Studi di Milano.
Clone this repository and run the scripts from the project root.
Audio examples are from ESC-50 (Piczak, 2015); see the original repository for per-clip licenses

## Analysis-to-script map
Numeric prefixes are stable script identifiers; the table maps them to analysis names.

| Analysis | Script(s) |
|---|---|
| Dataset inspection | 01_inspect_dataset.py |
| Waveform and spectrogram views | 02_waveform.py; 03_spectrogram.py |
| MFCC example and feature table | 04_mfcc.py; 05_build_features.py |
| Historical MFCC PCA and K-means | 06_pca_kmeans.py |
| Baseline classification and comparison | 07_classify.py; 08_compare_models.py |
| Fold and error analysis | 09a_analyze_fold_results.py; 09b_analyze_errors.py |
| Earlier paired comparison | 10_compare_models_paired.py |
| Historical report/audit/package | 11_generate_final_report.py; 12_audit_experiment.py; 13_prepare_submission.py; 14_prepare_reproducibility.py |
| Baseline importance | 15_explainability.py |
| Baseline prediction reproduction | 16_verify_feature_reproduction.py |
| Three-representation audio feature comparison | 17_compare_feature_sets.py |
| Combined held-out permutation importance | 18_explain_combined.py |
| Retrained feature-group ablation | 19_feature_ablation.py |
| Six audio-case preparation | 20_prepare_audio_cases.py |
| Two-space clustering, 20-seed stability, per-class metrics, McNemar, importance plots and consistency audit | 21_report_analysis.py |
| Silence-fraction/RMS association | 22_analyze_silence.py |
| RMS ablation, class covariance and exact-zero diagnostics | 23_rms_diagnostics.py |
| Five-page report | report/build_report.py |

Use report/build_report.py to generate the paper; scripts 11-14 are earlier report, audit and packaging utilities.

## Reproduce report analyses
From the extracted project root in a Python environment containing requirements.txt:

```bat
python scripts/21_report_analysis.py
python scripts/23_rms_diagnostics.py
python report/build_report.py
```

The clustering script reads supplied features/predictions from outputs/stage17, importance/reproduction records from outputs/stage18 and predictions from outputs/stage19. It writes outputs/report_analysis. The RMS diagnostic script uses the supplied feature and silence-fraction tables, retrains 20 models and writes outputs/rms_diagnostics. The report also reads supplied stage17/stage19 summaries, outputs/silence_analysis/correlations.csv and report/figures/combined_confusion.png.
Font files and their license are included under report/fonts to keep PDF rendering portable.
The PDF is generated from report/build_report.py. The accompanying report/ESC10_Report_Editable.md is a text export; edit the builder to regenerate the PDF.

## Reproduce earlier numerical experiments

```bat
python scripts/16_verify_feature_reproduction.py
python scripts/18_explain_combined.py
python scripts/19_feature_ablation.py
```

These use included feature tables. Scripts write their named output directories; use a separate copy when preserving archived results.
Full waveform reproduction requires the official ESC-50 dataset and attribution:
https://github.com/karolpiczak/ESC-50
Restore data/ESC-50-master/audio/*.wav and data/ESC-50-master/meta/esc50.csv, then run:

```bat
python scripts/17_compare_feature_sets.py
python scripts/18_explain_combined.py
python scripts/19_feature_ablation.py
python scripts/20_prepare_audio_cases.py
python scripts/21_report_analysis.py
python scripts/22_analyze_silence.py
python scripts/23_rms_diagnostics.py
python report/build_report.py
```

The complete waveform corpus and Python environment are external dependencies. Six illustrative WAVs are included under outputs/stage20/audio. The official metadata and source commit used for the silence analysis are recorded under outputs/silence_analysis. Audio loading uses librosa.

## Environment and scientific interpretation
requirements.txt contains package names, not a guaranteed lockfile. Historical extraction and reproduction environments are recorded in outputs/stage17/protocol.json and outputs/stage18/provenance.json; the clustering analysis environment, parameters and input/script hashes are in outputs/report_analysis/provenance.json. Check reproduced predictions before comparing environments.
K-means uses full standardized spaces with k=10, k-means++ initialization, n_init=10, Lloyd updates, tol=1e-4 and max_iter=300. The sensitivity analysis uses random_state 0-19 separately for both spaces; mean and sample SD (ddof=1) summarize those 20 runs. Each run selects the lowest-inertia solution among its 10 initializations, not the highest-ARI solution. Seed 42 is a separate retained display run and is not included in the 20-seed summary. PCA uses full SVD only for plotting. NMI uses arithmetic normalization. True labels do not enter scaling/centroid fitting. Cluster IDs are arbitrary and do not align between feature sets.

| Space | Features | ARI mean ± SD | NMI mean ± SD |
|---|---:|---:|---:|
| MFCC | 26 | 0.2854 ± 0.0200 | 0.4762 ± 0.0147 |
| Combined | 38 | 0.3704 ± 0.0236 | 0.5379 ± 0.0131 |

Combined scores higher on both measures at every paired seed (20/20). This is initialization stability on one fixed dataset, not an independent-data confidence interval. Individual runs, paired differences and summaries are in clustering_seed_metrics.csv, clustering_paired_seeds.csv and clustering_stability.csv. The retained seed-42 values are in clustering_metrics.csv (MFCC ARI/NMI 0.2742/0.4687; combined 0.3822/0.5562).

Per-class metrics pool 400 OOF predictions. McNemar uses paired correctness for the same filenames/folds; both asymptotic continuity-corrected and exact binomial p-values are supplied. The p-values are nominal because CV training sets overlap and analysis is post-hoc. Details and limitations are consolidated in the paper.

## Prediction and numerical consistency checks
The consistency audit validates stored predictions and summaries without fitting classifiers. Machine-readable results are in outputs/report_analysis/consistency_audit.json.

| Evidence | Count / result | Source |
|---|---|---|
| Main feature comparison | 3 representations × 2 models × 400 clips = 2,400 OOF predictions | outputs/stage17/predictions.csv |
| Combined-model reproduction before importance | 2 models × 5 folds × 80 test clips = 800 predictions; archived mismatch count 0 | outputs/stage18/reproduction_checks.csv; scripts/18_explain_combined.py |
| Feature ablation | 5 representations × 2 models × 5 folds = 50 fits; 4,000 OOF predictions | outputs/stage19/predictions.csv; scripts/19_feature_ablation.py |
| RMS ablation and full-model check | 2 representations × 2 models × 5 folds = 20 fits; 1,600 OOF predictions, including 800 full-model predictions reproduced with zero mismatches | outputs/rms_diagnostics/predictions.csv; reproduction_checks.csv |
| Shared main/ablation predictions | 2,400 one-to-one matches; 0 mismatches | joined by representation, model, fold and filename |
| Permutation records | 2 models × 5 folds × (38 features + 3 groups) × 5 repeats = 2,050 | outputs/stage18/permutation_repeats.csv |
| Importance aggregation | 410 fold means and all 82 feature/group summaries agree with repeat records | checked by scripts/21_report_analysis.py |
| SVM paired correctness | 294 both correct; 44 both wrong; 47 corrected; 15 new errors | outputs/report_analysis/mcnemar.json |

Continuity-corrected McNemar: (abs(47-15)-1)^2/(47+15) = 15.50; asymptotic p = 0.0000825053 and exact two-sided binomial p = 0.0000577837. The paper reports p<0.001 for each. Combined-model reproduction metrics are also checked against the archived 800 predictions.

Forest correct counts by fold (MFCC → combined): 59→64, 59→65, 62→61, 65→70, 57→65; totals 302→325. See forest_fold_comparison.csv. All errors with counts >=4 are listed in svm_directional_errors.csv: helicopter→chainsaw (5), chainsaw→sea waves (4), clock tick→crackling fire (4), crackling fire→clock tick (4), helicopter→rain (4), rain→sea waves (4).

The MFCC reproduction record reports allclose at rtol=1e-5 and atol=1e-6, with maximum absolute difference 1.508789e-5 (outputs/stage17/mfcc_reproduction.json). Input hashes and recorded environments accompany the numerical outputs.

## Feature interpretation and literature comparison
The stored one-based names mfcc_01_mean and mfcc_02_mean correspond to MFCC c0 mean and c1 mean, respectively. In librosa's orthonormal DCT-II of the 40-band log-power Mel spectrum, c0 is proportional to the sum of log band energies. It is gain-sensitive but is not identical to RMS or the logarithm of total energy. MFCC c0 mean and RMS SD lead the SVM ranking; RMS SD leads Forest. Top-ten values and fold SDs are preserved in outputs/report_analysis/top10_importance.csv; negative values in the full rankings and Table 6 are retained.

Piczak's original paper, Section 3.2, reports 72.7% ESC-10 Forest accuracy using MFCC/ZCR features and excluding c0. Our Forest results are 75.50% (MFCC) and 81.25% (combined); settings and extraction differ, so the report treats these as cross-study context. Source: https://www.karolpiczak.com/papers/Piczak2015-ESC-Dataset.pdf. Pretrained PANNs, AST and BEATs are discussed qualitatively; no ESC-50 score is presented as an ESC-10 result.

## Silence fraction and RMS variability
All 400 original ESC-10 WAV files were obtained from the official repository at the commit recorded in outputs/silence_analysis/source.json. Their SHA-256 hashes match outputs/stage17/audio_hashes.csv, and filename/class/fold metadata matches the feature table. Recomputed RMS SD matches the archived time_rms_std for all 400 clips (rtol=1e-5, atol=1e-7; maximum absolute difference 1.49e-8).

Audio is loaded as mono at 22,050 Hz with librosa. RMS uses 2,048-sample frames and a 512-sample hop, matching feature extraction. For the silence proxy, only frames fully contained in the recording are used; artificial boundary padding from centered analysis windows is excluded. The primary definition is frame RMS < 0.01 times the maximum interior-frame RMS of that clip (-40 dB). Thus, the threshold is fixed relative to each clip, not a common absolute amplitude; -30 and -50 dB are sensitivity settings. The correlated target is the archived RMS SD, which retains the original centered-frame definition.

| Class | n | Mean low-energy frames (%) | Pearson r | Spearman rho |
|---|---:|---:|---:|---:|
| ALL | 400 | 19.09 | 0.345 | 0.484 |
| chainsaw | 40 | 1.92 | 0.312 | 0.376 |
| clock tick | 40 | 13.73 | 0.104 | 0.054 |
| crackling fire | 40 | 2.55 | 0.463 | 0.017 |
| crying baby | 40 | 8.79 | 0.185 | 0.250 |
| dog | 40 | 33.16 | -0.159 | -0.076 |
| helicopter | 40 | 2.97 | 0.065 | 0.126 |
| rain | 40 | 0.00 | Undefined | Undefined |
| rooster | 40 | 53.47 | -0.118 | -0.185 |
| sea waves | 40 | 1.11 | 0.155 | 0.115 |
| sneezing | 40 | 73.17 | 0.058 | 0.065 |

Rain correlations are undefined at -40 dB because all 40 silence fractions are zero. The pooled positive association is not a uniform within-class pattern: rank correlations are smaller, sometimes negative, and often close to zero. In crackling fire, Pearson r=0.463 but Spearman rho=0.017, indicating that the two association measures give markedly different pictures; the per-class scatterplots show why the linear coefficient should not be read as a general monotonic pattern.

| Relative threshold | Pooled Pearson r | Pooled Spearman rho |
|---|---:|---:|
| -30 dB | 0.339 | 0.461 |
| -40 dB | 0.345 | 0.484 |
| -50 dB | 0.312 | 0.440 |

Low-energy frames are an operational proxy: they may reflect digital padding, natural pauses or weak sound. Correlation with RMS SD does not establish that padding causes high permutation importance. Both statistics derive from frame RMS, and absolute RMS SD remains sensitive to gain. P-values in correlations.csv are nominal, unadjusted values for descriptive analysis; they are not used for confirmatory claims. NaN means that a correlation is undefined, rather than zero.

To reproduce with the official waveform corpus:

```bat
python scripts/22_analyze_silence.py --audio-dir "data/ESC-50-master/audio"
python scripts/23_rms_diagnostics.py
python report/build_report.py
```

Use --audio-dir to point to an existing ESC-50 audio folder if it is stored elsewhere. The analysis stops if any of the 400 clips is missing, a file hash differs, or RMS SD fails reproduction. Results are included under outputs/silence_analysis: clip_silence_fractions.csv (400 clips × 3 thresholds), correlations.csv (pooled and ten-class results), audio_rms_verification.csv, the ten-panel silence_rms_by_class.png, official metadata, source identity and environment/parameter provenance. No classifier is retrained by scripts/22_analyze_silence.py; scripts/23_rms_diagnostics.py performs the separate model ablation.

## RMS ablation and class effects

The RMS ablation drops exactly time_rms_mean and time_rms_std, leaving 36 columns in their original order. Both models are retrained on the same five official folds with the original settings: training-fold StandardScaler followed by RBF-SVM (C=10, gamma=scale), and an unscaled Forest with 300 trees and random_state=42. The 38-feature models are fitted again first; all 800 predictions match the archived combined-model predictions exactly. This is a post-hoc comparison of fixed learning recipes: gamma and Forest feature subsampling adapt to dimensionality.

| Representation | Dimensions | SVM accuracy | Forest accuracy |
|---|---:|---:|---:|
| MFCC (archived reference) | 26 | 77.25% | 75.50% |
| Combined | 38 | 85.25% | 81.25% |
| Combined without RMS mean and SD | 36 | 81.00% | 78.00% |

Dropping both RMS columns lowers accuracy by 4.25 percentage points for SVM and 3.25 points for Forest. Both reduced models remain above the MFCC reference. This is not removal of all energy or padding information: c0 and other descriptors remain sensitive to signal level or temporal occupancy. It therefore does not establish robustness to padding. Fold-level scores, macro-F1, predictions and reproduction checks are supplied under outputs/rms_diagnostics.

To quantify class composition, the diagnostic script decomposes population covariance into between-class and within-class terms. At −40 dB, total covariance is 0.003978; the between-class term is 0.004030 and the within-class term is −0.000052. The between-class share slightly exceeds 100% because the within-class term is negative; these are covariance components, not percentages of explained variance. After subtracting the class mean from each variable, pooled Pearson correlation is −0.012 rather than 0.345. The corresponding centered values are −0.042 at −30 dB and −0.050 at −50 dB. These descriptive results support the statement that the pooled positive association is dominated by class differences. Class labels are used only in this diagnostic, never as classifier inputs or to normalize test features.

Exact-zero RMS frames are counted separately from relative low-energy frames. At least one such interior frame occurs in 34/40 rooster clips (85.0%), 33/40 sneezing clips (82.5%) and 0/40 rain clips (0%). These percentages describe the fraction of clips containing a zero frame, not the fraction of frames that are zero. Exact zeros are more specific than a relative threshold for detecting digitally silent segments, but alone do not establish whether a segment arose from dataset padding, natural recording pauses or earlier processing. Per-class counts and frame fractions are in exact_zero_by_class.csv.

```bat
python scripts/23_rms_diagnostics.py
```

No WAV files are needed for this script. It reads the supplied features and previously measured silence fractions. class_covariance.csv and provenance.json preserve all components, settings, input hashes and library versions.

## Six selected audio cases
These examples were selected deterministically by filename, preferring distinct classes within each transition. They are illustrative, not a random sample. They are supplementary inspection material; no listening annotations were collected. Spectrograms have per-clip reference levels, not a common absolute-loudness scale.

| Filename | Transition | True class | MFCC | Combined |
|---|---|---|---|---|
| 1-100032-A-0.wav | corrected | dog | clock_tick | dog |
| 1-17565-A-12.wav | corrected | crackling_fire | clock_tick | crackling_fire |
| 1-116765-A-41.wav | both_wrong | chainsaw | sea_waves | sea_waves |
| 1-172649-A-40.wav | both_wrong | helicopter | chainsaw | rain |
| 1-181071-A-40.wav | new_error | helicopter | helicopter | rain |
| 2-141584-A-38.wav | new_error | clock_tick | clock_tick | crackling_fire |

Each linked image contains the waveform and spectrogram of the identified clip:

- Dog correction: [1-100032-A-0](outputs/stage20/figures/1-100032-A-0.png).
- Crackling-fire correction: [1-17565-A-12](outputs/stage20/figures/1-17565-A-12.png).
- Persistent chainsaw error: [1-116765-A-41](outputs/stage20/figures/1-116765-A-41.png).
- Persistent helicopter error: [1-172649-A-40](outputs/stage20/figures/1-172649-A-40.png).
- New helicopter error: [1-181071-A-40](outputs/stage20/figures/1-181071-A-40.png).
- New clock-tick error: [2-141584-A-38](outputs/stage20/figures/2-141584-A-38.png).

The corresponding WAVs are in outputs/stage20/audio and numerical notes in outputs/stage20/audio_case_notes.csv. Current pooled mean/SD features do not encode event order. Original examples are five-second mono recordings at 44.1 kHz; display features were computed at 22.05 kHz.

