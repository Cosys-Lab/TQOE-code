"""Matplotlib colours and defaults for the Principles of Echolocation in Bats and Machines figures (same as the Acoustic Explorations blog)."""
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import ListedColormap

MAGENTA = "#B10091"  # main result, our method
TEAL = "#3f9a9a"     # second series
GREY = "#7d8590"     # baselines, reference lines
AMBER = "#f2a33a"    # rare fourth series only
NAVY = "#0f1e2e"     # covers and dark backgrounds
# Colour maps (HRTFs, beam patterns, sonar images): parula, as in the lab's HRTF figures (Jan, 2026-10-31: not hot).
# parula.csv copied from `2026 - HRTF SSL/bat3d/viz/parula.csv`.
CMAP = ListedColormap(np.loadtxt(Path(__file__).with_name("parula.csv"), delimiter=","), name="parula")
if "parula" not in mpl.colormaps:
    mpl.colormaps.register(CMAP)


def apply():
    """Set the shared figure defaults: Computer Modern text, large fonts, the series colours."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "axes.formatter.use_mathtext": True,
        "mathtext.fontset": "cm",
        "font.size": 11,
        "legend.fontsize": 9.5,                  # legends at 9.5 pt (Jan, 2026-11-23: 8 pt was too small)
        "legend.title_fontsize": 9.5,
        "axes.prop_cycle": mpl.cycler(color=[MAGENTA, TEAL, GREY, AMBER]),
        "axes.grid": True,                       # always grid lines (Jan, 2026-10-31)
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "image.cmap": "parula",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,                      # TrueType text in PDFs (vector, selectable), not Type 3
    })
    _install_print_sizes()


# ------------------------------------------------------------------------------------------ printed text sizes
# Jan, 2026-11-24: "the legend text of figures varies somewhat over the book, that looks unprofessional". A figure
# is drawn at some size and scaled into the page by \includegraphics, so its text is printed at the code size times
# that scale (an audit found 4 to 14 pt). Before a figure of a chapter is saved, its text is therefore set so that
# it PRINTS at these sizes in pt (body text 11 pt, captions 10 pt), whatever the figure size and include width.
PRINT_PT = dict(tick=8.0, label=9.0, title=9.0, legend=8.5, other_min=7.2, other_max=9.0)   # 7.2: the audit reads 7.0 as 6.9 (tight box vs PDF scale)
TEXTWIDTH_PT = 455.24                         # A4, inner 2.7 cm, outer 2.3 cm (common/tqoe-book.sty)


def _include_width_pt(path):
    """Printed width in pt of figure `path` (Book/<chapter>/figures/<name>), from \\includegraphics in that
    chapter's tex/chapter.tex. None if the figure is not included by width (or not a chapter figure)."""
    import re
    p = Path(path).resolve()
    tex = p.parent.parent / "tex" / "chapter.tex"
    if p.parent.name != "figures" or not tex.exists():
        return None
    src = tex.read_text(encoding="utf-8")
    for m in re.finditer(r"\\includegraphics\[([^\]]*)\]\{figures/" + re.escape(p.stem) + r"(\.pdf|\.png)?\}", src):
        w = re.search(r"width\s*=\s*([\d.]*)\s*\\(?:linewidth|textwidth)", m.group(1))
        if w:
            return (float(w.group(1)) if w.group(1) else 1.0) * TEXTWIDTH_PT
        w = re.search(r"width\s*=\s*([\d.]+)\s*(cm|mm|in)", m.group(1))
        if w:
            return float(w.group(1)) * {"cm": 28.4528, "mm": 2.84528, "in": 72.27}[w.group(2)]
    return None


def _set_print_sizes(fig, width_pt):
    """Set every text of `fig` so that it prints at PRINT_PT when the saved (tight) figure is width_pt wide."""
    import matplotlib.text as mtext
    from matplotlib.legend import Legend
    for _ in range(2):                         # the tight box depends on the sizes: two passes settle it
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        scale = width_pt / (bb.width * 72.27)              # tight box in inches; printed pt per code pt
        role = {}
        for ax in fig.axes:
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                role[id(t)] = "tick"
            if hasattr(ax, "get_zticklabels"):
                for t in ax.get_zticklabels():
                    role[id(t)] = "tick"
            for t in (ax.xaxis.label, ax.yaxis.label, getattr(getattr(ax, "zaxis", None), "label", None)):
                if t is not None:
                    role[id(t)] = "label"
            for t in (ax.title, ax._left_title, ax._right_title):
                role[id(t)] = "title"
        legends = [a.get_legend() for a in fig.axes if a.get_legend()] + list(fig.legends)
        for lg in legends:
            for t in lg.get_texts() + [lg.get_title()]:
                role[id(t)] = "legend"
        if getattr(fig, "_suptitle", None) is not None:
            role[id(fig._suptitle)] = "title"
        for t in fig.findobj(mtext.Text):
            if not t.get_text().strip() or not t.get_visible():
                continue
            r = role.get(id(t), "other")
            if r == "other":
                printed = min(max(t.get_fontsize() * scale, PRINT_PT["other_min"]), PRINT_PT["other_max"])
            else:
                printed = PRINT_PT[r]
            t.set_fontsize(printed / scale)
        for lg in legends:                      # keep the legend handles in proportion to the new text
            lg._fontsize = PRINT_PT["legend"] / scale


def print_lines(fig):
    """Opt in: when `fig` is saved as a chapter figure that is drawn wider than it prints, scale its lines, markers,
    arrows and ticks up by 1 / scale, so that they PRINT at their code widths, like those of a figure drawn at print
    size. The layout stays exactly as drawn (leftovers pass 2026-11-25: figures drawn much wider than their print
    width had thin lines, and shrinking the figure instead moved ticks, legends and labels)."""
    fig._tqoe_print_lines = True
    return fig


def _scale_lines(fig, width_pt):
    import matplotlib.collections as mcoll
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    if getattr(fig, "_tqoe_lines_done", False):     # a second save of the same figure (pdf and png)
        return
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    k = (bb.width * 72.27) / width_pt                 # code pt per printed pt
    if k <= 1.05:
        return
    fig._tqoe_lines_done = True
    ticks, axes_ticks = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if axis is None:
                continue
            for which, tl in (("major", axis.get_major_ticks()), ("minor", axis.get_minor_ticks())):
                for t in tl:
                    ticks.update((id(t.tick1line), id(t.tick2line)))
                if tl:
                    axes_ticks.append((ax, axis, which, tl[0]._size, tl[0]._width))
    seen = set()
    for a in fig.findobj():
        if id(a) in seen or id(a) in ticks:
            continue
        seen.add(id(a))
        if isinstance(a, mlines.Line2D):
            a.set_linewidth(a.get_linewidth() * k)
            a.set_markersize(a.get_markersize() * k)
            a.set_markeredgewidth(a.get_markeredgewidth() * k)
        elif isinstance(a, mpatches.FancyArrowPatch):
            a.set_linewidth(a.get_linewidth() * k)
            a.set_mutation_scale(a.get_mutation_scale() * k)
        elif isinstance(a, mpatches.Patch):
            a.set_linewidth(a.get_linewidth() * k)
        elif isinstance(a, mcoll.Collection):
            a.set_linewidths(np_asarray(a.get_linewidths()) * k)
            if isinstance(a, mcoll.PathCollection) and len(a.get_sizes()):
                a.set_sizes(np_asarray(a.get_sizes()) * k * k)
    for ax, axis, which, size, width in axes_ticks:    # tick_params also moves the tick labels out with the ticks
        name = {ax.xaxis: "x", ax.yaxis: "y"}.get(axis, "z")
        ax.tick_params(axis=name, which=which, length=size * k, width=width * k)


def np_asarray(x):
    return np.asarray(x, dtype=float)


def _install_print_sizes():
    import matplotlib.figure as mfig
    if getattr(mfig.Figure.savefig, "_tqoe", False):
        return
    orig = mfig.Figure.savefig

    def savefig(self, fname, *args, **kwargs):
        w = None
        if isinstance(fname, (str, Path)):
            try:
                w = _include_width_pt(fname)
            except Exception:                   # never block a save on the audit
                w = None
        if w:
            _set_print_sizes(self, w)
            if getattr(self, "_tqoe_print_lines", False):
                _scale_lines(self, w)
        return orig(self, fname, *args, **kwargs)

    savefig._tqoe = True
    mfig.Figure.savefig = savefig


def available(*paths):
    """True when every input path exists. Photos and panels taken from published papers are not in the public code
    release (github.com/Cosys-Lab/TQOE-code): there a figure that needs one is skipped with a note, while the book's
    own build has them all."""
    missing = [Path(p) for p in paths if not Path(p).exists()]
    if missing:
        print("skipped, not in this release:", ", ".join(p.name for p in missing))
    return not missing
