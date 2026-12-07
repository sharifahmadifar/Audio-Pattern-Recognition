"""Compile the reviewed LaTeX source without silently regenerating it."""
from pathlib import Path
import csv
import json
import shutil
import subprocess
import tempfile

from pypdf import PdfReader

TEX_DIR = Path(__file__).resolve().parent / "latex"
ROOT = TEX_DIR.parents[1]


PDF = Path(__file__).resolve().with_name("DataSEC_Report_Sharif_Ahmadifar.pdf")


def check_report_inputs() -> None:
    """Stop when the hand-reviewed report's headline values no longer match outputs."""
    source = (TEX_DIR / "main.tex").read_text(encoding="utf-8")
    with (ROOT / "outputs/results/classification_summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    svm = next(row for row in rows if row["model"] == "SVM_RBF" and row["feature_set"] == "combined")
    extended = json.loads((ROOT / "outputs/stage24/extended_summary.json").read_text())
    checks = {
        "0.8861": float(svm["accuracy_mean"]),
        "0.8008": float(svm["macro_f1_mean"]),
        "0.740": float(next(row for row in extended["ordered_block"] if row["model"] == "SVM_RBF")["macro_f1_mean"]),
        "0.721": float(next(row for row in extended["ordered_block"] if row["model"] == "MLP")["macro_f1_mean"]),
        "0.681": float(next(row for row in extended["ordered_block"] if row["model"] == "Random_Forest")["macro_f1_mean"]),
        "0.980": float(extended["auc"]["macro_auc"]),
    }
    for printed, value in checks.items():
        if printed not in source or abs(float(printed) - value) > 0.00055:
            raise ValueError(f"Report value {printed} is absent or stale (current result {value:.5f}); review main.tex before compiling")
    with (ROOT / "outputs/stage24/ordered_block_assignments.csv").open(newline="") as handle:
        assignments = list(csv.DictReader(handle))
    seen = {}
    for row in assignments:
        digest, fold = row["audio_sha256"], row["block_fold"]
        if digest in seen and seen[digest] != fold:
            raise ValueError("Exact WAV duplicates cross corrected filename-block folds")
        seen[digest] = fold
    if len(assignments) != 4292 or len({row["clip_id"] for row in assignments}) != 4292:
        raise ValueError("Filename-block assignments do not cover the full dataset")


def article_fallback(source: str) -> str:
    """Use a two-column article only if IEEEtran is unavailable locally."""
    old = r"\documentclass[conference,a4paper]{IEEEtran}"
    if not source.startswith(old):
        raise ValueError("Unexpected report preamble; review fallback before building")
    new = r"""\documentclass[a4paper,twocolumn,10pt]{article}
\pdfmapfile{+cm.map}
\usepackage[pdftex,margin=16mm,top=16mm,bottom=16mm]{geometry}
\newenvironment{IEEEkeywords}{\par\noindent\textbf{Index Terms--}}{\par}
\let\originalbibliography\thebibliography
\renewcommand{\thebibliography}[1]{\originalbibliography{#1}\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\setlength{\columnsep}{6mm}
\setlength{\textfloatsep}{8pt}
\setlength{\floatsep}{7pt}
\setlength{\intextsep}{7pt}
"""
    rendered = (new + source[len(old):]).replace(
        r"\usepackage{amsmath,booktabs,graphicx,url}",
        r"\usepackage{amsmath,booktabs,url}" "\n" r"\usepackage[pdftex]{graphicx}")
    author = (r"\author{\IEEEauthorblockN{Sharif Ahmadifar}"
              "\n" + r"\IEEEauthorblockA{Dipartimento di Informatica, Universit\`a degli Studi di Milano\\"
              "\n" + r"Audio Pattern Recognition}}")
    if author not in rendered:
        raise ValueError("Unexpected author block; review article fallback")
    rendered = rendered.replace(author, r"\author{Sharif Ahmadifar}"
                                "\n" + r"\date{\small Dipartimento di Informatica, Universit\`a degli Studi di Milano\\ Audio Pattern Recognition}")
    return rendered


def build() -> None:
    check_report_inputs()
    compiler = shutil.which("pdflatex")
    if compiler is None:
        raise SystemExit("Install a TeX distribution or compile report/latex/main.tex on Overleaf.")
    source = (TEX_DIR / "main.tex").read_text(encoding="utf-8")
    has_ieee = subprocess.run(["kpsewhich", "IEEEtran.cls"], capture_output=True, text=True).stdout.strip() if shutil.which("kpsewhich") else ""
    with tempfile.TemporaryDirectory() as name:
        build_dir = Path(name)
        tex = TEX_DIR / "main.tex"
        if not has_ieee:
            tex = build_dir / "main_article.tex"
            tex.write_text(article_fallback(source), encoding="utf-8")
        command = [compiler, "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={build_dir}", str(tex)]
        for _ in range(2):
            result = subprocess.run(command, cwd=TEX_DIR, capture_output=True, text=True, errors="replace")
            if result.returncode:
                raise RuntimeError("LaTeX compilation failed:\n" + "\n".join(result.stdout.splitlines()[-30:]))
        compiled = build_dir / ("main.pdf" if has_ieee else "main_article.pdf")
        pages = len(PdfReader(compiled).pages)
        if pages not in (4, 5):
            raise ValueError(f"The course requires a 4-5 page report. The generated document has {pages} pages.")
        shutil.copyfile(compiled, PDF)
    print(f"Built {PDF} ({pages} pages; {'IEEEtran' if has_ieee else 'two-column article fallback'})")


if __name__ == "__main__":
    build()
