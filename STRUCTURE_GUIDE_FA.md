# راهنمای نسخهٔ اصلاح‌شدهٔ ساختار کد

کد اصلی هر مرحله اکنون داخل فایل شماره‌دار مربوط به همان مرحله است.
فایل scripts/datasec_utils.py فقط ابزارهای مشترک، تنظیمات، ارزیابی مشترک مدل‌ها و مدیریت آرگومان‌های اجرا را نگه می‌دارد.
استخراج ویژگی از یک کلیپ و آموزش/ارزیابی مشترک، چون در چند آزمایش استفاده می‌شوند، همچنان مشترک هستند.
فایل 24_extended_analysis.py از قبل کد مستقل داشت و تغییر نکرده است.

## جایگزینی روی کامپیوتر

1. زیپ را در یک مسیر موقت استخراج کن.
2. از پوشهٔ scripts فعلی نسخهٔ پشتیبان بگیر و کل آن را با scripts جدید جایگزین کن.
3. فایل‌های README.md، FILE_MANIFEST.csv، STRUCTURE_GUIDE_FA.md و REFACTOR_VALIDATION.json جدید را در پوشهٔ اصلی کپی کن.
4. data، DATASEC.zip، .venv و Syllabus را نگه دار. outputs و report تغییری نکرده‌اند و نیاز به جایگزینی ندارند.
5. اگر فایل‌های قبلی در VS Code باز هستند، آن‌ها را ببند و نسخه‌های جدید را دوباره باز کن.

## اجرا

در ترمینال از پوشهٔ اصلی پروژه:

```bat
py -3.12 scripts\12_audit_experiment.py
py -3.12 -m unittest discover -s tests -v
```

فایل مرحله را می‌توان با Run Python File in Terminal در VS Code نیز اجرا کرد؛ Interpreter باید کتابخانه‌های requirements.txt را داشته باشد.
مراحل پردازش صدا به دیتاست کامل نیاز دارند؛ مراحل آموزش می‌توانند خروجی‌های ذخیره‌شده را بازنویسی کنند.
این تغییر ساختاری، الزام فایل run_primary_pipeline.bat به .venv را تغییر نداده است.

## کنترل انجام‌شده

هر ۱۵ تست موفق بود؛ Audit نتایج ذخیره‌شده موفق بود؛ واردکردن هر ۲۴ ماژول و اتصال به مرحلهٔ درست بررسی شد.
ساختار دستوری توابع منتقل‌شده، پس از حذف پیشوند ارجاع به ابزار مشترک، با نسخهٔ اصلی برابر است.
تمام ۱۴۶ فایل گزارش و خروجی نسخهٔ اصلی بدون تغییر بایتی حفظ شده‌اند.
آموزش کامل مجدد از فایل‌های صوتی در این بازآرایی انجام نشده است.

## محل کد هر مرحله

| فایل | تابع اصلی |
|---|---|
| `scripts/01_inspect_dataset.py` | `inspect_dataset` |
| `scripts/02_waveform.py` | `waveform` |
| `scripts/03_spectrogram.py` | `spectrogram` |
| `scripts/04_mfcc.py` | `mfcc` |
| `scripts/05_build_features.py` | `build_features` |
| `scripts/06_pca_kmeans.py` | `pca_kmeans` |
| `scripts/07_classify.py` | `classify` |
| `scripts/08_compare_models.py` | `compare_models` |
| `scripts/09a_analyze_fold_results.py` | `fold_analysis` |
| `scripts/09b_analyze_errors.py` | `error_analysis` |
| `scripts/10_compare_models_paired.py` | `paired_comparison` |
| `scripts/11_generate_final_report.py` | `generate_report_data` |
| `scripts/12_audit_experiment.py` | `audit` |
| `scripts/13_prepare_submission.py` | `prepare_submission` |
| `scripts/14_prepare_reproducibility.py` | `reproducibility` |
| `scripts/15_explainability.py` | `explainability` |
| `scripts/16_verify_feature_reproduction.py` | `verify_reproduction` |
| `scripts/17_compare_feature_sets.py` | `feature_set_comparison` |
| `scripts/18_explain_combined.py` | `group_importance` |
| `scripts/19_feature_ablation.py` | `rms_ablation` |
| `scripts/20_prepare_audio_cases.py` | `audio_cases` |
| `scripts/21_report_analysis.py` | `report_analysis` |
| `scripts/22_analyze_silence.py` | `silence_analysis` |
| `scripts/23_rms_diagnostics.py` | `rms_diagnostics` |
