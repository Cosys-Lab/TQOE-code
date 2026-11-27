"""Figures and numbers for TQOE Book 21.1, "Conclusions and Open Questions". Writes figures/*.pdf and figures/numbers.tex."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402,F401

FIG = HERE / "figures"


def main():
    FIG.mkdir(exist_ok=True)
    apply()


if __name__ == "__main__":
    main()
