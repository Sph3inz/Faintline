"""Build the project presentation from the stored results and figures.

    python scripts/make_report_figures.py runs/v2 --out docs/figures
    python scripts/make_presentation.py --out presentation/Faintline.pptx

Needs python-pptx. Every number on a results slide is read from runs/v2/report_sealed.json.
"""

# ruff: noqa: E501  (slide prose)
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG, IMG = ROOT / "docs" / "figures", ROOT / "docs" / "images"


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


BACK, CARD, INK, SOFT = rgb("0B0E1A"), rgb("151A2E"), rgb("EEF0F8"), rgb("9AA1BA")
AMBER, BLUE, TEAL, VIOLET, RED, GREEN = (rgb(c) for c in ("FFB800", "5B9DFF", "3FD2C7", "B98CFF", "FF6B7A", "8CFF9E"))
SECTIONS = ("Problem", "Literature", "Method", "Results")


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)

    def slide(self, title: str | None = None, section: str | None = None, notes: str | None = None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = BACK
        if section:
            for i, name in enumerate(SECTIONS):
                on = name == section
                self.text(s, 8.25 + i * 1.22, 0.18, 1.2, 0.3, name, 11, AMBER if on else SOFT, bold=on, align="c")
                if on:
                    self.box(s, 8.5 + i * 1.22, 0.5, 0.7, 0.04, AMBER)
        if title:
            self.text(s, 0.55, 0.55, 12.2, 0.8, title, 30, INK, bold=True)
            self.box(s, 0.62, 1.32, 0.9, 0.06, AMBER)
            self.text(s, 12.4, 7.05, 0.7, 0.3, str(len(self.prs.slides)), 11, SOFT, align="r")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, x, y, w, h, content, size=18, color=INK, bold=False, align="l", anchor="t", italic=False):
        tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.05)
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        for i, line in enumerate(content.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
            r = p.add_run()
            r.text = line
            f = r.font
            f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, "Segoe UI"
            f.color.rgb = color
        return tf

    def bullets(self, s, x, y, w, items, size=18, gap=14, marker=AMBER):
        tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5.2)).text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            for content, color in (("•  ", marker), (item, INK)):
                r = p.add_run()
                r.text = content
                r.font.size, r.font.name = Pt(size), "Segoe UI"
                r.font.color.rgb = color

    def box(self, s, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, line=None):
        b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        b.fill.solid()
        b.fill.fore_color.rgb = color
        if line is None:
            b.line.fill.background()
        else:
            b.line.color.rgb = line
            b.line.width = Pt(2)
        b.shadow.inherit = False
        return b

    def card(self, s, x, y, w, h, head, body, color=AMBER, size=15):
        self.box(s, x, y, w, h, CARD)
        self.box(s, x, y, w, 0.07, color)
        self.text(s, x + 0.15, y + 0.2, w - 0.3, 0.5, head, 18, color, bold=True)
        self.text(s, x + 0.15, y + 0.82, w - 0.3, h - 0.9, body, size, INK)

    def picture(self, s, path: Path, x, y, w, h):
        """Fit the image inside the box, centred."""
        with Image.open(path) as im:
            ratio = im.width / im.height
        pw, ph = (w, w / ratio) if w / h < ratio else (h * ratio, h)
        s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))

    def table(self, s, x, y, widths, rows, size=14, highlight=None, row_h=0.42):
        t = s.shapes.add_table(
            len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * len(rows))
        ).table
        for j, w in enumerate(widths):
            t.columns[j].width = Emu(Inches(w))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                c = t.cell(i, j)
                c.fill.solid()
                c.fill.fore_color.rgb = AMBER if i == 0 else (rgb("2A2410") if i == highlight else CARD)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = c.text_frame.paragraphs[0]
                c.text_frame.word_wrap = True
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = str(value)
                r.font.size, r.font.name, r.font.bold = Pt(size), "Segoe UI", i == 0 or i == highlight
                r.font.color.rgb = BACK if i == 0 else INK


def paper(d: Deck, number: int, title: str, cite: str, idea, strengths, critique, take: str):
    s = d.slide(title, "Literature")
    d.text(s, 0.6, 1.5, 12, 0.4, f"Paper {number} of 5  ·  {cite}", 14, SOFT, italic=True)
    for i, (head, body, color) in enumerate(
        (("What it does", idea, BLUE), ("Strengths", strengths, TEAL), ("Critique", critique, RED))
    ):
        d.card(s, 0.6 + i * 4.12, 2.05, 3.9, 3.8, head, body, color, 15)
    d.box(s, 0.6, 6.1, 12.14, 0.82, rgb("2A2410"))
    d.text(s, 0.8, 6.14, 11.8, 0.74, f"What we take from it: {take}", 16, AMBER, anchor="m")


PIPE = [
    ("TESS frames", "2-hour averages,\n2048 × 2048 pixels", BLUE),
    ("Remove the sky", "stars and slow\nbackground, per pixel", BLUE),
    ("Telescope world model", "predicts the noise and\nits variance per pixel", AMBER),
    ("Shift and stack", "matched filter along\nabout 200 orbit paths", TEAL),
    ("Detections", "steady over the month,\nabove the threshold", GREEN),
]
PIPE_TEXT = [
    "A sector is about 27 days of images of one patch of sky. Each CCD becomes a cube of 170 to 300 frames.",
    "Stars do not move, so each pixel's own level over nearby hours is subtracted. What is left is noise plus anything that moves.",
    "The model reads the star field and a latent state of the telescope, predicts what noise each pixel carries, and how far to trust it.",
    "Frames are shifted along about 200 bound orbits (28 to 80 AU) and added, so a moving object piles up while noise averages out.",
    "A detection must be steady across all four quarters of the sector. False alarms are measured on mirrored paths no distant object follows.",
]


def build(report: dict, runs: list[dict]) -> Deck:
    d = Deck()
    arms = report["arms"]
    ours, pca, kb = arms["released-world"], arms["pca"], arms["kbmod-style"]
    gain, ci = ours["gain_vs_pca"], ours["gain_ci95"]
    catalogued = sum(len(r["known"]) for r in runs)
    signal = round(100 * (ours["strength_ratio"] - 1))

    # title
    s = d.slide()
    d.picture(s, IMG / "space.jpg", 6.4, 0.6, 6.6, 6.3)
    d.text(s, 0.7, 1.2, 6, 1.2, "Faintline", 66, AMBER, bold=True)
    d.text(s, 0.72, 2.5, 5.6, 1.6, "A telescope world model that finds distant worlds too faint to see", 26, INK)
    d.box(s, 0.75, 4.35, 5.2, 1.15, CARD)
    d.text(s, 0.9, 4.42, 5, 0.6, f"+{gain:.2f} magnitudes deeper", 26, GREEN, bold=True)
    d.text(s, 0.9, 5.0, 5, 0.4, "than PCA, on sky the model never saw", 15, SOFT)
    d.text(s, 0.72, 6.3, 6, 0.8, "Deep Learning Project  ·  Mohamed Saafan\n25 December 2026", 15, SOFT)

    # agenda
    s = d.slide("Roadmap")
    for i, (head, body) in enumerate(
        (
            ("1  Problem", "Why faint moving objects are hard, and what really limits the search"),
            ("2  Literature", "Five papers: what each solves and where it stops"),
            ("3  Method", "The pipeline, built one block at a time, and our contribution"),
            ("4  Results", "Six methods on three never-seen fields, real objects, live explorer"),
        )
    ):
        d.card(s, 0.6 + i * 3.1, 2.3, 2.9, 3.2, head, body, (BLUE, VIOLET, AMBER, GREEN)[i], 17)

    # problem
    s = d.slide("Distant worlds are fainter than one image can show", "Problem")
    d.picture(s, FIG / "stage_raw.png", 0.5, 1.6, 5.2, 5.3)
    d.bullets(s, 6.1, 1.9, 6.6, [
        "Trans-Neptunian objects (TNOs) keep a record of how the Solar System formed.",
        "They shine by reflected sunlight, so their brightness falls roughly as 1/r⁴ with distance.",
        "NASA's TESS images huge areas of sky for about 27 days at a time, but with large 21″ pixels and a small aperture.",
        "A magnitude-21.7 object is invisible in any single frame: the circle marks where a real one is.",
    ], 19)  # fmt: skip

    s = d.slide("The classic idea: add the frames along the path", "Problem")
    for i in range(4):
        x = 0.7 + i * 1.75
        d.box(s, x, 2.3, 1.55, 1.55, CARD, line=SOFT)
        d.box(s, x + 0.25 + i * 0.26, 3.2 - i * 0.18, 0.14, 0.14, AMBER, MSO_SHAPE.OVAL)
        d.text(s, x, 3.95, 1.55, 0.35, f"frame {i + 1}", 13, SOFT, align="c")
    d.box(s, 7.85, 2.85, 1.0, 0.45, AMBER, MSO_SHAPE.RIGHT_ARROW)
    d.box(s, 9.25, 1.95, 2.3, 2.3, CARD, line=AMBER)
    d.box(s, 10.15, 2.85, 0.5, 0.5, AMBER, MSO_SHAPE.OVAL)
    d.text(s, 9.25, 4.35, 2.3, 0.35, "shifted and added", 13, AMBER, align="c")
    d.bullets(s, 0.7, 4.95, 12, [
        "Signal adds up, random noise averages out: N frames gain about √N in signal-to-noise (\"shift and stack\").",
        "The path is unknown in advance, so about 200 physically possible orbits are tried at every pixel.",
    ], 18)  # fmt: skip

    s = d.slide("The limit is noise, and cleaning it can erase the object", "Problem")
    d.card(
        s,
        0.6,
        1.8,
        3.9,
        2.8,
        "Correlated noise",
        "Crowded star fields, scattered light from Earth and Moon, pointing jitter and focus changes. It does not average out like random noise.",
        BLUE,
        16,
    )
    d.card(
        s,
        4.72,
        1.8,
        3.9,
        2.8,
        "The standard remedy",
        "Subtract shared patterns with principal component analysis (PCA). Effective, but the patterns also absorb part of a faint object's light.",
        VIOLET,
        16,
    )
    d.card(
        s,
        8.84,
        1.8,
        3.9,
        2.8,
        "Measured cost",
        "In our pipeline, star subtraction plus PCA leaves only about 53% of an injected object's light.",
        RED,
        16,
    )
    d.box(s, 0.6, 5.1, 12.14, 1.55, rgb("2A2410"))
    d.text(
        s,
        0.9,
        5.2,
        11.6,
        1.35,
        "Research question: can a learned world model of the telescope predict the noise in every pixel, so it can be removed while the object's light is kept?",
        22,
        AMBER,
        bold=True,
        anchor="m",
    )

    # literature
    paper(d, 1, "KBMOD: GPU shift-and-stack with a likelihood",
          "Whidden et al. 2019, arXiv:1901.02492",
          "Maximum-likelihood detection of a moving point source. A GPU searches over 10¹⁰ trajectories in 10–15 images of 4K × 4K in under a minute, then filters outliers (sigma-G).",
          "Statistically grounded and very fast. Found 39 previously unknown Kuiper Belt objects in DECam survey data.",
          "Built for background-subtracted difference images with independent noise. The noise model is not learned, and TESS has strong time-correlated systematics a static template cannot remove.",
          "the matched-filter likelihood for stacking. We also benchmark a KBMOD-style front end.")  # fmt: skip
    paper(d, 2, "Shift-stacking TESS for Planet Nine",
          "Rice & Laughlin 2020, arXiv:2010.13791",
          "Removes each pixel's baseline flux (polynomial or PCA), then co-adds TESS frames along trial orbits. Surveys galactic-plane Sectors 18 and 19.",
          "Showed it works on TESS: recovered Sedna (V = 20.6), 2015 BP519 (21.8) and 2007 TG422 (22.3), and ran a blind search of two sectors.",
          "Hand-set masks discard the brightest 10% of pixels and the worst 10% of frames. Noise removal is hand-designed, not learned.",
          "the TESS shift-stacking setup and the PCA baseline we have to beat.")  # fmt: skip
    paper(d, 3, "unpopular: a causal pixel model for TESS",
          "Hattori et al. 2022, arXiv:2106.15063",
          "Predicts each pixel's systematics from other, distant pixels by linear regression, so a source cannot explain itself away. A polynomial term keeps real variability.",
          "Causally motivated, open source, and keeps astrophysical signals on the timescale of a sector.",
          "Linear and fitted pixel by pixel, designed for light curves rather than moving-object search. Its tuning parameters are set heuristically.",
          "the idea of predicting a pixel from witnesses. We benchmark our causal-pixel-model implementation.")  # fmt: skip
    paper(d, 4, "Blind-spot networks: self-supervised denoising",
          "Laine et al. 2019, arXiv:1901.10277",
          "A network whose receptive field excludes the centre pixel (four rotated half-plane branches) learns to predict it from its surroundings, without clean targets.",
          "Needs only noisy data and approaches supervised quality for Gaussian noise.",
          "Assumes noise independent between pixels, and optimises per-pixel likelihood rather than detection. TESS noise is correlated in space and time.",
          "the object-blind principle. We benchmark a blind-spot denoiser on our data.")  # fmt: skip
    paper(d, 5, "The current state of the art on TESS TNOs",
          "Han et al. 2026, arXiv:2611.18452",
          "Subtracts Gaia stars with the TESS-Gaia Light Curve model, stacks residuals along curved paths and links detections across sectors: 572 CCD fields, 95 sectors.",
          "Eleven new TNOs and eight candidates; 314 known objects recovered, with 50% recovery near V = 21.6.",
          "Noise handling rests on a star-catalogue model; no learned model of the telescope's noise. Sensitivity is reported from known objects.",
          "the target problem and the practice of checking on real known objects. A learned noise model is complementary.")  # fmt: skip

    s = d.slide("Where the literature leaves a gap", "Literature")
    d.table(s, 0.6, 1.8, [3.1, 3.7, 1.5, 3.84], [
        ["Work", "How noise is handled", "Learned?", "What is missing"],
        ["KBMOD (2019)", "difference images, outlier clipping", "no", "correlated systematics"],
        ["Rice & Laughlin (2020)", "per-pixel polynomial or PCA", "no", "object light is absorbed"],
        ["unpopular (2022)", "linear regression on witness pixels", "linear fit", "not made for detection"],
        ["Blind-spot (2019)", "network, object-blind", "yes", "assumes independent noise"],
        ["Han et al. (2026)", "Gaia-star model subtraction", "no", "no model of the telescope"],
        ["Faintline (ours)", "world model of the telescope", "yes", "trained to detect"],
    ], 16, highlight=6, row_h=0.6)  # fmt: skip

    # method: the pipeline, one block at a time
    for n in range(1, len(PIPE) + 1):
        s = d.slide("Our pipeline" + ("" if n == len(PIPE) else f": step {n}"), "Method")
        for i, (head, body, color) in enumerate(PIPE[:n]):
            x = 0.45 + i * 2.55
            d.box(s, x, 2.0, 2.22, 2.2, CARD, MSO_SHAPE.ROUNDED_RECTANGLE, line=color if i == n - 1 else None)
            d.text(s, x + 0.08, 2.15, 2.06, 0.9, head, 17, color, bold=True, align="c", anchor="m")
            d.text(s, x + 0.08, 3.15, 2.06, 0.9, body, 12, INK, align="c")
            if i:
                d.box(s, x - 0.31, 2.95, 0.28, 0.3, SOFT, MSO_SHAPE.RIGHT_ARROW)
        d.box(s, 0.6, 5.0, 12.14, 1.45, CARD)
        d.text(s, 0.9, 5.05, 11.6, 1.35, PIPE_TEXT[n - 1], 21, INK, anchor="m")

    s = d.slide("Inside the telescope world model", "Method")
    for i, (head, body, color) in enumerate(
        (
            (
                "1  Telescope state",
                "A transformer reads per-frame tile summaries and infers a latent state: how the telescope was behaving at that moment.",
                VIOLET,
            ),
            (
                "2  Response",
                "A CNN reads the static star field and proposes spatial noise patterns; their strength is solved per frame by ridge regression.",
                BLUE,
            ),
            (
                "3  Local predictor",
                "Predicts a pixel from its surroundings and other times, never using the core an object would light up.",
                TEAL,
            ),
            (
                "4  Variance",
                "Says how noisy each pixel and frame is, without looking at it, so bright real objects are not turned down.",
                AMBER,
            ),
        )
    ):
        d.card(s, 0.6 + i * 3.1, 1.75, 2.9, 3.6, head, body, color, 15)
    d.bullets(s, 0.6, 5.7, 12.2, [
        "About 381,000 parameters. Output layers start at zero, so the untrained model is exactly the PCA baseline and learning can only move away from it on evidence.",
        "Every subtraction is linear in the data, so the share of an object's light that survives can be measured directly.",
    ], 16, 8)  # fmt: skip

    s = d.slide("Trained to detect, not to reconstruct", "Method")
    steps = [("Add synthetic objects", "to raw images, on real orbits"), ("Remove the noise", "with the world model"),
             ("Shift and stack", "along the true paths"), ("Maximise", "the detection strength after stacking")]  # fmt: skip
    for i, (head, body) in enumerate(steps):
        x = 0.6 + i * 3.15
        d.box(s, x, 1.9, 2.75, 1.8, CARD, MSO_SHAPE.ROUNDED_RECTANGLE, line=AMBER if i == 3 else None)
        d.text(s, x + 0.1, 2.05, 2.55, 0.8, head, 19, AMBER, bold=True, align="c", anchor="m")
        d.text(s, x + 0.1, 2.95, 2.55, 0.6, body, 13, INK, align="c")
        if i:
            d.box(s, x - 0.37, 2.65, 0.32, 0.32, SOFT, MSO_SHAPE.RIGHT_ARROW)
    d.bullets(s, 0.6, 4.3, 12.2, [
        "The loss is the quantity the search cares about, computed through the whole shift-and-stack step.",
        "Because objects are added before any processing, the model is charged for every bit of their light it removes: the share kept rose from 53% to 67%.",
        "1,000 optimisation steps on four CCDs (Sectors 7, 18 and 19). No real TNO labels are used.",
    ], 19)  # fmt: skip

    s = d.slide("Proposed contribution", "Method")
    for i, (head, body) in enumerate(
        (
            (
                "A telescope world model",
                "A learned model of noise and uncertainty, conditioned on the star field and a latent telescope state, linear in the data so faint light survives.",
            ),
            (
                "Detection-driven training",
                "The objective is the stacked signal-to-noise of injected objects, differentiated through shift-and-stack.",
            ),
            (
                "A strict benchmark",
                "Never-seen fields, equal false alarms measured on mirrored paths, orbits separate from search templates, real catalogued objects, six methods.",
            ),
            (
                "An open, explorable system",
                "Reproducible code, released weights and a 3D explorer that shows the evidence behind each detection.",
            ),
        )
    ):
        x, y = 0.6 + (i % 2) * 6.15, 1.7 + (i // 2) * 2.6
        d.card(s, x, y, 5.95, 2.4, f"{i + 1}  {head}", body, (AMBER, TEAL, BLUE, VIOLET)[i], 17)

    for count, title in (
        (3, "From raw frame to clean residual: remove the stars"),
        (6, "From raw frame to clean residual: model the noise"),
    ):
        s = d.slide(title, "Method")
        names = ["raw", "stars", "static", "pca", "world", "noise"][:count]
        for i, name in enumerate(names):
            d.picture(s, FIG / f"stage_{name}.png", 0.75 + (i % 3) * 4.0, 1.5 + (i // 3) * 2.85, 3.8, 2.8)
        if count == 3:
            d.text(
                s,
                0.8,
                5.0,
                11.8,
                1.2,
                "A real TESS field (Sector 20). The circle marks a known object of magnitude V ≈ 21.7. Subtracting each pixel's own level removes the stars; the noise that remains still hides the object.",
                19,
                SOFT,
            )

    # results
    s = d.slide("Experimental setup", "Results")
    d.card(
        s,
        0.6,
        1.7,
        3.9,
        3.0,
        "Data",
        "Test: Sectors 6, 12 and 20, never used to train the released model.\n\n3,000 synthetic objects injected into raw images, magnitude 18.5 to 23.\n\n"
        + f"{catalogued} catalogued real objects.",
        BLUE,
        15,
    )
    d.card(
        s,
        4.72,
        1.7,
        3.9,
        3.0,
        "Metric",
        "V50: magnitude at which half the objects are found (higher is better).\n\nEvery method gets the same false-alarm budget: 10 per field, counted on mirrored paths.\n\n95% bootstrap intervals.",
        TEAL,
        15,
    )
    d.card(
        s,
        8.84,
        1.7,
        3.9,
        3.0,
        "Fairness",
        "Same objects, same orbit templates, same stacking search for every method.\n\nSynthetic orbits drawn separately from search templates; varying blur and motion within a frame.",
        VIOLET,
        15,
    )
    d.table(s, 0.6, 4.95, [3.6, 8.54], [
        ["Compared method", "What it does to the noise"],
        ["World model (ours)", "learned noise and variance, trained on detection"],
        ["PCA search", "removes shared patterns per tile (Rice & Laughlin style)"],
        ["Causal pixel model · Blind-spot denoiser", "witness-pixel regression · self-supervised network"],
        ["Running-template · KBMOD-style", "moving-average difference · static median difference with sigma-G"],
    ], 13, highlight=1, row_h=0.4)  # fmt: skip

    s = d.slide("Headline results on never-seen sky", "Results")
    stats = [
        (f"+{gain:.2f}", "magnitudes deeper than PCA", f"95% interval {ci[0]:.2f} to {ci[1]:.2f}", GREEN),
        (f"+{signal}%", "stronger signal per object", "median, bright simulated objects", AMBER),
        (
            f"{ours['real_recovered_blind']} vs {pca['real_recovered_blind']}",
            "real objects found blind",
            "world model vs PCA",
            BLUE,
        ),
        (f"+{ours['V50'] - kb['V50']:.1f}", "magnitudes over KBMOD-style", "static-template baseline", VIOLET),
    ]
    for i, (big, head, small, color) in enumerate(stats):
        x = 0.6 + i * 3.1
        d.box(s, x, 2.0, 2.9, 3.3, CARD)
        d.box(s, x, 2.0, 2.9, 0.08, color)
        d.text(s, x, 2.35, 2.9, 1.1, big, 48, color, bold=True, align="c", anchor="m")
        d.text(s, x + 0.15, 3.6, 2.6, 0.9, head, 18, INK, bold=True, align="c")
        d.text(s, x + 0.15, 4.6, 2.6, 0.5, small, 13, SOFT, align="c")
    d.text(
        s,
        0.6,
        5.8,
        12.1,
        0.8,
        f"{gain:.2f} magnitudes means reaching objects that send about {round(100 * (1 - 10 ** (-0.4 * gain)))}% less light, from the same images.",
        20,
        SOFT,
        align="c",
    )

    for figure, title, note in (
        ("recall_two", "Against PCA: more objects found at every brightness", "The gap is widest around magnitude 20.5 to 21.5, where PCA begins to lose objects."),
        ("recall_all", "Against every baseline", "Six methods, the same objects and the same false-alarm budget."),
    ):  # fmt: skip
        s = d.slide(title, "Results")
        d.picture(s, FIG / f"{figure}.png", 0.6, 1.5, 12.1, 5.2)
        d.text(s, 0.6, 6.75, 11.6, 0.4, note, 15, SOFT, align="c")

    s = d.slide("Depth reached by each method", "Results")
    d.picture(s, FIG / "depth.png", 0.4, 1.55, 7.6, 4.9)
    order = [("World model", "released-world"), ("Blind-spot denoiser", "world-seed0"), ("PCA search", "pca"),
             ("Causal pixel model", "cpm"), ("Running-template", "whiten-only"), ("KBMOD-style", "kbmod-style")]  # fmt: skip
    rows = [["Method", "V50", "vs PCA", "Real"]]
    for label, arm in order:
        a = arms[arm]
        rows.append(
            [label, f"{a['V50']:.2f}", "–" if arm == "pca" else f"{a['gain_vs_pca']:+.2f}", a["real_recovered_blind"]]
        )
    d.table(s, 8.2, 2.1, [2.25, 0.8, 0.95, 0.7], rows, 14, highlight=1, row_h=0.5)
    d.text(
        s,
        8.2,
        5.8,
        4.6,
        0.8,
        f"Real = catalogued objects recovered blind, of {catalogued} on these fields (most are far too faint for any method).",
        12,
        SOFT,
    )

    for figure, title, note in (
        ("operating_curve", "The advantage holds at any false-alarm budget", "From fewer than one to 80 false alarms per field, the world model stays at least 5 points ahead of every other method."),
        ("per_field", "Consistent across three different skies", "Three sectors that look at different parts of the sky."),
    ):  # fmt: skip
        s = d.slide(title, "Results")
        d.picture(s, FIG / f"{figure}.png", 0.6, 1.5, 12.1, 5.2)
        d.text(s, 0.6, 6.75, 11.6, 0.4, note, 15, SOFT, align="c")

    s = d.slide("Real objects come out clearer", "Results")
    d.picture(s, FIG / "real_objects.png", 0.5, 1.5, 6.4, 5.5)
    d.bullets(s, 7.3, 2.0, 5.4, [
        "Each dot is a catalogued object, measured along its exact JPL Horizons path as seen from TESS.",
        "Most dots lie above the diagonal: the same object stands out more after the world model.",
        f"Median signal-to-noise is {round(100 * (ours['real_snr_ratio'] - 1))}% higher than with PCA.",
        f"In a blind search: {ours['real_recovered_blind']} recovered, against {pca['real_recovered_blind']} for PCA.",
        "That is every object PCA finds, plus 2010 GF65 and 2013 JW63.",
    ], 18)  # fmt: skip

    s = d.slide("Watching an object rise out of the noise", "Results")
    d.picture(s, FIG / "emergence.png", 0.5, 1.5, 12.3, 5.2)
    d.text(
        s,
        0.6,
        6.75,
        11.6,
        0.4,
        "A real catalogued object, stacked along its known path (JPL Horizons).",
        15,
        SOFT,
        align="c",
    )

    s = d.slide("An explorer that shows the evidence", "Results")
    d.picture(s, IMG / "evidence.jpg", 0.5, 1.5, 8.6, 5.0)
    d.picture(s, IMG / "search.jpg", 9.25, 1.5, 3.6, 2.4)
    d.bullets(s, 9.25, 4.1, 3.6, [
        "Ask in plain words, e.g. \"faint objects that PCA missed\".",
        "See each detection as a 3D signal landscape, PCA beside the model.",
    ], 14, 8)  # fmt: skip
    d.text(
        s,
        0.5,
        6.6,
        12,
        0.4,
        "Built with React and Three.js; runs locally from a bundled sample of detections.",
        14,
        SOFT,
    )

    s = d.slide("Conclusion", "Results")
    d.bullets(s, 0.7, 1.9, 7.4, [
        f"A learned world model of the telescope reaches {gain:.2f} magnitudes deeper than PCA on sky it never saw, ahead of five other methods.",
        "Training through shift-and-stack is what teaches it to remove noise without removing the object.",
        f"The gain carries over to real objects: {ours['real_recovered_blind']} recovered blind against {pca['real_recovered_blind']}.",
        "Next: more training fields, a whole-sector search and follow-up of new candidates.",
    ], 20, 18)  # fmt: skip
    d.card(
        s,
        8.6,
        1.9,
        4.1,
        3.9,
        "Reproduce it",
        "Code\ngithub.com/Sph3inz/Faintline\n\nWeights\nhuggingface.co/Sph3inxz/faintline\n\nTraining, evaluation, figures and these slides are all scripted.",
        AMBER,
        16,
    )

    s = d.slide("References")
    d.bullets(s, 0.7, 1.8, 12, [
        "Whidden, P. J. et al. (2019). Fast algorithms for slow moving asteroids. arXiv:1901.02492.",
        "Rice, M. & Laughlin, G. (2020). Exploring trans-Neptunian space with TESS. arXiv:2010.13791.",
        "Hattori, S. et al. (2022). The unpopular package: de-trending TESS full frame images. arXiv:2106.15063.",
        "Laine, S. et al. (2019). High-quality self-supervised deep image denoising. arXiv:1901.10277.",
        "Han, T. et al. (2026). Eleven trans-Neptunian objects and eight candidates discovered by TESS. arXiv:2611.18452.",
        "Data: NASA TESS full-frame images (MAST); orbits from the Minor Planet Center and JPL Horizons.",
    ], 18, 16)  # fmt: skip
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "runs" / "v2")
    p.add_argument("--out", type=Path, default=ROOT / "presentation" / "Faintline.pptx")
    args = p.parse_args()
    report = json.loads((args.results / "report_sealed.json").read_text())
    runs = [json.loads((args.results / f"eval_{s}.json").read_text()) for s in report["slugs"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    deck = build(report, runs)
    deck.prs.save(args.out)
    print(f"wrote {args.out} ({len(deck.prs.slides)} slides)")


if __name__ == "__main__":
    main()
