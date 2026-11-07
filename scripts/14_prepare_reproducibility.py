
r"""Stage 14: Record dependencies and prepare manual review."""

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import ast
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "outputs" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Imported modules and their pip package names
DISTRIBUTIONS = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "joblib": "joblib",
    "seaborn": "seaborn",
    "yaml": "PyYAML",
    "tabulate": "tabulate",
    "tqdm": "tqdm",
    "torch": "torch",
    "h5py": "h5py",
}

REVIEW_TOKENS = (
    "StandardScaler",
    "fit_transform(",
    ".fit(",
    "Pipeline(",
    "make_pipeline(",
    "train_mask",
    "test_mask",
    "SVC(",
    "RandomForestClassifier(",
)

imports = set()
review_lines = []
parse_errors = []

source_files = sorted(SCRIPTS.glob("*.py"))

if not source_files:
    raise FileNotFoundError(
        f"No Python scripts found in {SCRIPTS}"
    )

# 1. Scan source files
for path in source_files:

    try:
        source = path.read_text(
            encoding="utf-8-sig"
        )
        tree = ast.parse(
            source, filename=str(path)
        )

    except (SyntaxError, UnicodeError) as error:
        parse_errors.append(f"{path.name}: {error}")
        continue

    for node in ast.walk(tree):

        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_markdown"
        ):
            imports.add("tabulate")

        if isinstance(node, ast.Import):
            imports.update(
                alias.name.split(".")[0]
                for alias in node.names
            )

        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
        ):
            imports.add(node.module.split(".")[0])

    for line_no, line in enumerate(
        source.splitlines(), 1
    ):
        if any(
            token in line for token in REVIEW_TOKENS
        ):
            preview = (
                line.strip()
                .replace("|", "\\|")[:140]
            )

            review_lines.append(
                f"| {path.name} | {line_no} | "
                f"`{preview}` |"
            )

# 2. Detect package versions
requested = sorted({
    DISTRIBUTIONS[module]
    for module in imports
    if module in DISTRIBUTIONS
}, key=str.lower)

pins = []
not_installed = []

for package in requested:

    try:
        pins.append(
            f"{package}=={version(package)}"
        )

    except PackageNotFoundError:
        not_installed.append(package)

# 3. Generate requirements.txt
requirements = ROOT / "requirements.txt"

if not_installed:
    print(
        "WARNING: Some packages are missing:",
        not_installed
    )
else:
    requirements.write_text(
        "\n".join(pins) + "\n",
        encoding="utf-8"
    )

# 4. Save complete environment snapshot
lock_path = (
    RESULTS / "stage14_environment_lock.txt"
)

freeze = subprocess.run(
    [sys.executable, "-m", "pip", "freeze"],
    capture_output=True,
    text=True,
    check=False
)

if freeze.returncode == 0:
    lock_path.write_text(
        freeze.stdout,
        encoding="utf-8"
    )
else:
    print("WARNING: pip freeze failed")

# 5. Generate manual review report
review = RESULTS / "stage14_manual_review.md"

lines = [
    "# Stage 14 - Reproducibility Review",
    "",
    f"- Python executable: {sys.executable}",
    f"- Python version: {sys.version.split()[0]}",
    f"- Scripts scanned: {len(source_files)}",
    "",
    "## Dependencies",
    "",
    f"- Detected packages: {', '.join(requested)}",
    f"- Missing packages: {not_installed}",
    "",
    "Automatic import detection may miss dependencies.",
    "",
    "## Manual Scientific Checks",
    "",
    "- [ ] Check for preprocessing leakage.",
    "- [ ] Confirm scaler is fitted on training data only.",
    "- [ ] Verify PCA and feature selection do not leak test data.",
    "- [ ] Verify five official ESC-10 folds.",
    "- [ ] Verify SVM and Random Forest hyperparameters.",
    "- [ ] Verify the definitions of the 26 features.",
    "- [ ] Check professor's assignment requirements.",
    "- [ ] Add dataset and scientific citations.",
    "",
    "## Training Code Locations",
    "",
    "| Script | Line | Code |",
    "|---|---:|---|",
]

lines.extend(
    review_lines or ["| None found | | |"]
)

lines += [
    "",
    "## Python Parsing Issues",
    "",
]

lines.extend(
    parse_errors or ["- None"]
)

review.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

# 6. Print results
print("\n=== STAGE 14 REPRODUCIBILITY ===")

print("Source scripts:", len(source_files))
print("Detected packages:", len(requested))
print("Missing packages:", not_installed or "none")

print(
    "requirements.txt:",
    requirements if not not_installed
    else "not written"
)

print("Manual review:", review)

if freeze.returncode == 0:
    print("Environment lock:", lock_path)

print(
    "SUCCESS: Stage 14 evidence prepared; "
    "manual checks are still required."
)
