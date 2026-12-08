"""Compile the editable TikZ graphical abstract to PDF and a 300 dpi PNG."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "results/bvddft/figures_jes"
SOURCES = {"charge": "graphical_abstract.tex", "cdft": "graphical_abstract_cdft.tex"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=SOURCES, default="charge")
    source = HERE / "figures" / SOURCES[parser.parse_args().variant]

    with tempfile.TemporaryDirectory(prefix="ionax-graphical-abstract-") as directory:
        build = Path(directory)
        subprocess.run(
            ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", f"-output-directory={build}", str(source)],
            check=True,
        )
        pdf = build / source.with_suffix(".pdf").name
        subprocess.run(
            ["pdftoppm", "-singlefile", "-png", "-r", "300", str(pdf), str(pdf.with_suffix(""))],
            check=True,
        )
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for extension in (".pdf", ".png"):
            shutil.copyfile(pdf.with_suffix(extension), OUTPUT / pdf.with_suffix(extension).name)


if __name__ == "__main__":
    main()
