@echo off
setlocal
cd /d "%~dp0"
set "DATASEC_DIR=%~1"
if not defined DATASEC_DIR set "DATASEC_DIR=data"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Virtual environment not found. Follow README.md setup first.
  exit /b 1
)
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
for %%S in (01_inspect_dataset 02_waveform 03_spectrogram 04_mfcc 05_build_features) do (
  "%PYTHON%" scripts\%%S.py --data-dir "%DATASEC_DIR%" || exit /b 1
)
for %%S in (06_pca_kmeans 07_classify 08_compare_models 09a_analyze_fold_results 09b_analyze_errors 10_compare_models_paired 11_generate_final_report 12_audit_experiment 14_prepare_reproducibility 17_compare_feature_sets 18_explain_combined 19_feature_ablation 21_report_analysis) do (
  "%PYTHON%" scripts\%%S.py || exit /b 1
)
"%PYTHON%" scripts\22_analyze_silence.py --data-dir "%DATASEC_DIR%" || exit /b 1
"%PYTHON%" scripts\24_extended_analysis.py || exit /b 1
"%PYTHON%" report\build_report.py || exit /b 1
echo DataSEC analysis and reviewed report complete.
