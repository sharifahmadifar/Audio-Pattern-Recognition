
r"""Stage 13: package the ESC-10 project as a REVIEW DRAFT.

Run on Windows from the project root:
    .venv\Scripts\python.exe scripts\13_prepare_submission.py

No new model training or extra Python packages are required.
"""

from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"
DEST = ROOT / "outputs" / "submission"
DEST.mkdir(parents=True, exist_ok=True)
PACKAGE = DEST / "ESC10_Submission_DRAFT.zip"

# Check known scientific deliverables.
issues = []
core_files = [
    RESULTS / "classification_summary.csv",
    RESULTS / "classification_fold_scores.csv",
    RESULTS / "classification_predictions.csv",
    RESULTS / "ESC10_Final_Report.md",
]

for path in core_files:
    if not path.is_file():
        issues.append(f"MISSING: {path.relative_to(ROOT)}")

# Read the Stage 12 audit
audit_path = RESULTS / "stage12_checks.csv"
audit_counts = Counter()

if audit_path.exists():
    try:
        with audit_path.open(
            encoding="utf-8-sig",
            newline=""
        ) as f:
            entries = list(csv.DictReader(f))

        if not entries or not {
            "status", "check"
        }.issubset(entries[0]):
            issues.append(
                "INVALID AUDIT: missing columns or rows"
            )
        else:
            for entry in entries:
                status = entry["status"].strip().upper()
                audit_counts[status] += 1

                if status != "PASS":
                    issues.append(
                        f"AUDIT {status}: {entry['check']}: "
                        f"{entry.get('detail', '')}"
                    )

    except Exception as exc:
        issues.append(
            f"UNREADABLE AUDIT: {type(exc).__name__}: {exc}"
        )
else:
    issues.append(
        "MISSING AUDIT: run scripts/12_audit_experiment.py"
    )

# Collect source files, results and figures
files = []

if SCRIPTS.exists():
    files.extend(
        (p, f"scripts/{p.name}")
        for p in sorted(SCRIPTS.glob("*.py"))
    )

if not files:
    issues.append("MISSING SOURCE: no Python scripts")

if RESULTS.exists():
    for p in sorted(RESULTS.iterdir()):
        if p.is_file() and p.suffix.lower() in {
            ".csv", ".md", ".json", ".txt"
        }:
            files.append((p, f"results/{p.name}"))

if FIGURES.exists():
    for p in sorted(FIGURES.iterdir()):
        if p.is_file() and p.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".svg"
        }:
            files.append((p, f"figures/{p.name}"))

req = ROOT / "requirements.txt"

if req.is_file():
    files.append((req, "requirements.txt"))
else:
    issues.append(
        "MISSING: requirements.txt "
        "(record exact dependencies before submission)"
    )

# Skip unusually large result files
MAX_SIZE = 25 * 1024 * 1024
chosen = []

for source, arcname in files:
    if source.stat().st_size > MAX_SIZE:
        issues.append(
            f"SKIPPED LARGE FILE: {arcname} (>25 MB)"
        )
    else:
        chosen.append((source, arcname))

# Generate README
readme = """# ESC-10 Audio Pattern Recognition Project

This is a review draft, not a certified final submission.

## Contents

- scripts/: Python training and analysis scripts
- results/: CSV files and scientific reports
- figures/: generated experimental figures
- SUBMISSION_CHECKLIST.md: remaining tasks
- FILE_MANIFEST.csv: SHA-256 checksums

## Reproduction

1. Obtain the original ESC dataset from an authorized source.
2. Restore the dataset directory layout expected by the scripts.
3. Create a Python virtual environment.
4. Install and verify the required dependencies.
5. Run the numbered scripts in order.
6. Compare regenerated results with saved CSV files.
7. Inspect the Stage 12 audit report.

Raw audio and the virtual environment are not included.

Before submission, verify preprocessing, official folds,
hyperparameters, citations, assignment requirements,
and report formatting.
"""

# Build submission checklist
manual_tasks = [
    "Resolve all FAIL and WARN audit items.",
    "Complete MANUAL audit checks.",
    "Verify preprocessing and model settings.",
    "Add the original dataset and scientific citations.",
    "Check the professor's formatting requirements.",
    "Review ZIP contents for sensitive or missing files.",
    "Reproduce the experiment in a clean environment.",
]

checklist = [
    "# ESC-10 Submission Checklist",
    "",
    "**Package status: DRAFT - MANUAL REVIEW REQUIRED**",
    "",
    "## Automated findings",
    "",
]

if issues:
    checklist.extend(f"- {issue}" for issue in issues)
else:
    checklist.append(
        "- No automated file or audit issues detected."
    )

checklist += [
    "",
    "## Manual sign-off",
    "",
]

for item in manual_tasks:
    checklist.append(f"- [ ] {item}")

checklist += [
    "",
    "Raw audio and the virtual environment are excluded.",
]

# Generate manifest with SHA-256 checksums
manifest_rows = []

for source, arcname in chosen:
    manifest_rows.append((
        arcname,
        source.stat().st_size,
        sha256(source.read_bytes()).hexdigest()
    ))

manifest_path = DEST / "FILE_MANIFEST.csv"

with manifest_path.open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "archive_path", "size_bytes", "sha256"
    ])
    writer.writerows(manifest_rows)

# Save documentation
(DEST / "README_SUBMISSION.md").write_text(
    readme, encoding="utf-8"
)

(DEST / "SUBMISSION_CHECKLIST.md").write_text(
    "\n".join(checklist), encoding="utf-8"
)

# Create ZIP package
with ZipFile(
    PACKAGE, "w", compression=ZIP_DEFLATED
) as archive:

    for source, arcname in chosen:
        archive.write(source, arcname)

    archive.writestr("README.md", readme)

    archive.writestr(
        "SUBMISSION_CHECKLIST.md",
        "\n".join(checklist)
    )

    archive.write(
        manifest_path, "FILE_MANIFEST.csv"
    )

# Verify ZIP integrity
with ZipFile(PACKAGE) as archive:
    bad_member = archive.testzip()

    if bad_member is not None:
        raise RuntimeError(
            f"ZIP verification failed: {bad_member}"
        )

# Final output
print("\n=== STAGE 13 - SUBMISSION DRAFT ===")
print("Included files:", len(chosen))
print("Stage 12 audit statuses:", dict(audit_counts))
print("Unresolved findings:", len(issues))

for issue in issues:
    print("-", issue)

print("Package:", PACKAGE)
print("Checklist:", DEST / "SUBMISSION_CHECKLIST.md")
print("Manifest:", manifest_path)

print(
    "SUCCESS: Draft ZIP created and verified. "
    "NOT YET APPROVED FOR SUBMISSION."
)
