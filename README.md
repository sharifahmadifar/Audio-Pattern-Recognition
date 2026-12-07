# Environmental sound classification on DataSEC v4

Sharif Ahmadifar · Audio Pattern Recognition · Università degli Studi di Milano

The project compares an RBF SVM, a random forest and an MLP on 22 environmental sound classes. It also examines k-means clusters and measures held-out feature-group importance. The paper is `report/DataSEC_Report_Sharif_Ahmadifar.pdf`. The editable IEEE source and its figures are under `report/latex/`.

## Dataset

Use `DATASEC.zip` from [DataSEC v4, Zenodo record 23097290](https://doi.org/10.5281/zenodo.23097290). The archive linked in the professor's email is the original Zenodo record and links to this version. The v4 release contains 4,292 WAVs, 22 top-level classes and 28 subclass folders. The DOI and [dataset paper](https://doi.org/10.1038/s41597-025-05991-w) are cited in the report. The repository description gives 18 h 26 min. The sum of the WAV durations used here is 17.41 h.

Verify the downloaded 4.6 GB archive in PowerShell with `Get-FileHash .\DATASEC.zip -Algorithm MD5`. The official checksum is `11e0ae0098ecf3d982ab5f7375c56844`. Extract the archive so that `data/DATASEC/` contains the class folders directly. `data/` may also contain the class folders directly. You can give the pipeline an absolute path to the parent or class root. The full dataset is downloaded separately. The six cases in `outputs/stage20/audio/` are unmodified examples from DataSEC v4, distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Review the packaged run without the dataset

From the extracted project directory in Windows Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python scripts\12_audit_experiment.py
python scripts\16_verify_feature_reproduction.py
```

Stage 12 recomputes the primary fold metrics and confusion matrices from predictions and verifies consistency with the manifest and features. Stage 16 retrains each model on each fold from the saved feature table and checks the out-of-fold predictions clip by clip. `outputs/results/environment_lock.json` records the revised experiment environment. Library and platform changes can affect numerical reproducibility. See `outputs/results/audio_reproduction.json` for the repeat check from the official WAVs.

## Rebuild from the official WAV files

```bat
run_primary_pipeline.bat
```

With the dataset in another location:

```bat
run_primary_pipeline.bat "E:\Datasets\DATASEC"
```

The pipeline writes a manifest with per-WAV hashes and the fixed fold assignment, creates signal plots, extracts audio features, fits and scores models, analyses clustering and model errors, runs the extended diagnostics, and compiles the reviewed LaTeX source. Full feature extraction and the extended diagnostics take longer than inspecting the packaged results. If the results change after rebuilding, the report compiler stops when headline numbers no longer match; review `report/latex/main.tex` against the new outputs before compiling. To try the extraction on a few files after stage 01, run `python scripts\05_build_features.py --data-dir "E:\Datasets\DATASEC" --limit 20`. The smoke output has a separate filename. To verify the stored feature table directly against the official WAVs, run `python scripts\16_verify_feature_reproduction.py --from-audio --data-dir "E:\Datasets\DATASEC"`.

For a local PDF rebuild, install a TeX distribution with `pdflatex`, `IEEEtran`, `booktabs` and TikZ, then run `python report\build_report.py`. If `IEEEtran` is unavailable, the builder uses a two-column article layout and still checks the 4-5 page requirement. Alternatively, upload the contents of `report/latex/` to Overleaf and compile `main.tex` with IEEEtran. The manually reviewed `main.tex` is the authoritative report source; `report/build_latex.py` is an earlier primary-results template generator and should not be run on this revision because it would replace the extended report. After regenerating the PDF, run `python scripts\13_prepare_submission.py` to repack the submission and regenerate `FILE_MANIFEST.csv` with the size and SHA-256 of every member except the inventory itself.

## Evaluation and diagnostics

- The fixed five-fold stratified group split uses seed 42. The archived fold assignment is in `outputs/metadata/datasec_manifest.csv`. Two same-label byte-identical pairs stay inside their respective folds. All files contribute to the metrics. Dataset filenames do not provide a complete recording-source map, so grouped WAV hashes alone cannot establish source-disjoint evaluation. If documented source IDs become available, stage 01 can union them with the hash groups using `--group-regex`. Regenerate downstream outputs for a new split.
- SVM and MLP fit their scalers using the outer training fold. Reported accuracy and macro-F1 are means over the held-out folds. SD describes fold variation. The primary models use 76 audio statistics. Duration-only SVM and majority predictions are diagnostics with the same held-out split. Their fold scores are in `outputs/report_analysis/baseline_fold_scores.csv`.
- K-means fits the full standardized feature vectors and PCA displays them in two dimensions. ARI, NMI and silhouette are descriptive; the 20-seed comparison measures variation between initializations.
- Group permutation in stage 18 measures how much macro-F1 decreases when a group of inputs is shuffled on each held-out fold. The RMS ablation in stage 19 refits the models with two fewer inputs. These procedures answer different questions. Stage 22 measures the fraction of low-energy frames relative to each clip's peak RMS.
- Outside the main pipeline, stages 15 and 20 can reproduce individual-feature importance and example audio cases. Stage 20 takes `--data-dir` when the WAVs are stored elsewhere. The bundled audio cases include labels, model predictions and waveform/spectrogram figures.

## Main result

The RBF SVM has the highest mean macro-F1 (0.8008) and accuracy (0.8861). MLP reaches 0.7586 and 0.8639. Random forest reaches 0.7493 and 0.8458. The source IDs, microphones, and recording sessions represented in unseen environments would require a separate validation protocol. See the report for the error analysis and feature-family comparisons.

## Revision (December 2026): extended analyses

`python scripts\24_extended_analysis.py` (feature table only, no audio, ~5 min) writes `outputs/stage24/`:
nested-CV SVM tuning, logistic regression / 5-NN / histogram gradient boosting, one-vs-rest ROC/AUC (`roc_svm.pdf`),
single-feature permutation, a nearest-neighbour file-number probe and an ordered-block 5-fold sensitivity analysis. The ordered-block difference does not measure source leakage directly: filename proximity has not been verified as a source identifier. The inner tuning uses clip-stratified folds and lacks source-disjoint validation.
The ordered-block outputs bundled here were corrected to keep one byte-identical pair on the same side of each split. All stage-24 outputs, including this sensitivity analysis, were recomputed in the pinned scikit-learn 1.9.1 environment, the same version as the primary results.

## Code layout (refactored)

Each numbered stage file contains its own implementation, rather than a three-line wrapper.
`datasec_utils.py` contains common audio/metadata helpers, feature extraction primitives,
model construction and cross-fold evaluation reused by multiple experiments, and CLI dispatch.
Existing imports of stage functions remain compatible through lazy dispatch.
Stage 24, numerical outputs, report sources and PDFs are unchanged.
See `STRUCTURE_GUIDE_FA.md` for replacement instructions and the stage-to-function map,
and `REFACTOR_VALIDATION.json` for validation. No full audio retraining was performed.
