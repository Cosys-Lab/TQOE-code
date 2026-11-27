"""Figure of The Questions of an Echolocator (Book/00.3, split from the Preface on 2026-11-24): the eight questions
of the book with the answers of the robot and of the bat. Writes figures/questions.pdf."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import GREY, MAGENTA, TEAL, apply  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"


# ------------------------------------------------------------------ the questions of an echolocator
# one row per chapter group: question number, question (None continues the question above), subtitle, robot, chapters, bat, chapters
QUESTIONS = [
    ("1", "Is Something There?", "Is Something There?",
     "Echo Level, Mirrors and Scatterers,\nthe Sonar Equation", "Chapters 2, 3",
     "The Same Air and the Same Echoes,\nthe Smallest Prey It Hears", "Chapters 3, 5"),
    ("2", "How Far, and How Fast?", "How Far, and How Fast?",
     "A Broadband Call and the Matched\nFilter, Velocity From One Ping", "Chapter 4",
     "Calls Shaped for Range or Doppler,\nFluttering Wings", "Chapter 5"),
    ("3", "From Which Direction?", "Many Microphones",
     "An Array Forms an Image,\nBetter Images With Error Bars", "Chapters 6, 7",
     "", ""),
    ("", None, "Two Ears",
     "Bat Heads for Robots,\nEars or Arrays", "Chapter 9",
     "Two Ears and a Nose,\nDirection From the Spectrum", "Chapter 8"),
    ("4", "How Is the Sensor Built?", "Building the Sensor",
     "Transducers, the Instrument,\nthe Design of the Array", "Chapters 10 to 12",
     "Outer Ears That Shape the HRTF,\nBeam Steering With the Nose", "Chapter 8"),
    ("5", "Where Am I Going?", "Moving Through the World",
     "Walls, Corners and Acoustic Flow,\nPoses, Graphs and Maps", "Chapters 13, 14",
     "Steering by Echo-Acoustic Flow,\nRecognizing Places by Their Echoes", "Chapters 13, 14"),
    ("6", "Can I Predict the Echo?", "Simulating and Learning",
     "Simulating Echoes, Learning the\nSensor, the Scene and the Task", "Chapters 15 to 18",
     "Simulated Bat Heads and Leaves,\nSonoNERF Predicts What It Hears", "Chapters 15, 17"),
    ("7", "What Is It Good For?", "Applications",
     "Air Leaks, Dust, Fog and Mud,\nBack to Radio Waves", "Chapter 20",
     "Gleaning Silent Prey From Leaves,\nFinding Flowers by Their Echoes", "Chapter 19"),
    ("8", "What Comes Next?", "Conclusions and Outlook",
     "Looking Back at the Answers,\nOpen Problems of In-Air Sonar", "Chapter 21",
     "Active Sensing as Bats Do It,\nQuestions for the Biologist", "Chapter 21"),
]
LIGHT_M, LIGHT_T, LIGHT_G = "#f8e8f5", "#e6f2f2", "#eef0f2"


def fig_questions():
    """The book along the questions of an echolocator: one row per part, the question with the part title below it,
    the answer of the robot (eRTIS) and that of the bat, each with the chapters that give it. Direction is one
    question with two parts, III for the robot's many microphones and IV for the bat's two ears."""
    n = len(QUESTIONS)
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    H = 1.0                                   # row pitch
    ax.set_xlim(0, 15.2); ax.set_ylim(-0.1, n * H + 0.75); ax.axis("off")
    xn, xq, xr, xb = 0.0, 0.75, 5.35, 10.3     # numeral, question, robot, bat
    wq, wr, wb = 4.4, 4.75, 4.75
    pad = 0.06

    def cell(x, y, w, h, fc, ec="none", ls="-"):
        ax.add_patch(FancyBboxPatch((x + pad, y + pad), w - 2 * pad, h - 2 * pad,
                                    boxstyle="round,pad=0,rounding_size=0.16", fc=fc, ec=ec, lw=0.9, ls=ls))

    for x, w, txt, col in ((xq, wq, "The Question", INK), (xr, wr, "The Robot", MAGENTA), (xb, wb, "The Bat", TEAL)):
        ax.text(x + 0.2, n * H + 0.22, txt, ha="left", va="bottom", fontsize=10.5, color=col)
        ax.plot([x + 0.12, x + w - 0.12], [n * H + 0.12] * 2, color=col, lw=1.6, solid_capstyle="round")

    for k, (num, q, sub, robot, rch, bat, bch) in enumerate(QUESTIONS):
        y = (n - 1 - k) * H
        # the question, merged over the rows it covers
        if q is not None:
            span = 1
            while k + span < n and QUESTIONS[k + span][1] is None:
                span += 1
            yq = y - (span - 1) * H
            cell(xq, yq, wq, span * H, LIGHT_G)
            ax.text(xn + 0.62, yq + span * H / 2, num, ha="right", va="center", fontsize=11, color=GREY)
            if span == 1:
                ax.text(xq + 0.25, y + H / 2 + 0.11, q, ha="left", va="center", fontsize=9.2, color=INK,
                        linespacing=1.05)
                if sub != q:
                    ax.text(xq + 0.25, y + 0.2, sub, ha="left", va="bottom", fontsize=7.3, color=GREY,
                            style="italic")
            else:
                ax.text(xq + 0.25, yq + span * H / 2, q, ha="left", va="center", fontsize=9.2, color=INK)
        if q is None or (k + 1 < n and QUESTIONS[k + 1][1] is None):
            ax.text(xq + wq - 0.25, y + H / 2, sub, ha="right", va="center", fontsize=7.3, color=GREY,
                    style="italic")
        for x, w, txt, ch, fc, col in ((xr, wr, robot, rch, LIGHT_M, MAGENTA), (xb, wb, bat, bch, LIGHT_T, TEAL)):
            if not txt:
                cell(x, y, w, H, "white", ec=col, ls=(0, (3, 2)))
                ax.text(x + w / 2, y + H / 2, "The bat forms no image",
                        ha="center", va="center", fontsize=7.3, color=GREY, style="italic")
                continue
            cell(x, y, w, H, fc)
            ax.text(x + 0.25, y + H / 2 + 0.12, txt, ha="left", va="center", fontsize=7.3, color=INK,
                    linespacing=1.08)
            ax.text(x + w - 0.22, y + 0.14, ch, ha="right", va="bottom", fontsize=6.6, color=col)
    fig.savefig(FIG / "questions.pdf"); plt.close(fig)


if __name__ == "__main__":
    apply()
    FIG.mkdir(exist_ok=True)
    fig_questions()
    print("wrote", ", ".join(p.name for p in sorted(FIG.glob("*.pdf"))))
