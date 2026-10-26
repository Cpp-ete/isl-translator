"""Crops the nine UML diagrams out of the team's StarUML export (ISL.pdf) into docs/lab11/figures/uml_*.png.

    python docs/lab11/extract_uml.py [path/to/ISL.pdf]      (default: ~/Downloads/ISL.pdf)

Only the dark diagram ink is used to find the crop box, so the light-grey StarUML watermark does not stretch it.
"""
import sys
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

PAGES = {2: "sequence", 3: "activity", 4: "state_machine", 5: "use_case", 6: "class", 7: "object",
         8: "package", 9: "component", 10: "deployment"}
OUT = Path(__file__).resolve().parent / "figures"


def main(pdf_path: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(pdf_path))
    for pno, name in PAGES.items():
        img = pdf[pno - 1].render(scale=3).to_pil().convert("RGB")
        ys, xs = np.where(np.asarray(img.convert("L")) < 150)
        pad = 25
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(img.width, xs.max() + pad), min(img.height, ys.max() + pad))
        img.crop(box).save(OUT / f"uml_{name}.png")
        print("wrote", name)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "ISL.pdf")
