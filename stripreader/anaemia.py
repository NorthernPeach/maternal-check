"""EXPERIMENTAL eyelid colour check, carried over from the first anaemia demo.

The redness cut-offs are illustrative only: they were not derived from patient
data and have no medical validity. Uses the same colour card as the strips.
"""
from dataclasses import dataclass

import numpy as np

from . import pipeline
from .color import to_lab, to_srgb

PALE_BELOW = 30.0       # CIELAB a* of the card-corrected inner eyelid
VERY_PALE_BELOW = 18.0
SPOT = 0.015            # radius of the sampled circle, as a share of photo width

ADVICE = {
    "normal": ("No strong signs of pallor",
               "This cannot rule out anaemia. If you feel unwell, get a blood test."),
    "lab": ("A blood test is recommended", "Ask for a haemoglobin test at a clinic."),
    "urgent": ("See a doctor urgently",
               "Please do not wait: visit a clinic or doctor as soon as you can."),
}


@dataclass
class Eyelid:
    seen: tuple         # RGB as photographed
    corrected: tuple    # RGB after card correction
    redness: float
    advice: str         # key of ADVICE


def card_correction(image, layout):
    """The colour matrix from the card in the photo. Raises pipeline.Retake."""
    matrix, _ = pipeline.correct_card(pipeline.flatten_card(image, layout), layout)
    return matrix


def read_spot(image, matrix, point):
    """Read the eyelid colour around point = (x, y), as shares of width and height."""
    height, width = image.shape[:2]
    cx, cy, radius = point[0] * width, point[1] * height, SPOT * width
    ys, xs = np.ogrid[:height, :width]
    pixels = image[(xs - cx) ** 2 + (ys - cy) ** 2 <= radius ** 2]
    usable = (pixels.max(axis=1) >= 35) & (pixels.min(axis=1) < 245)  # no shadow or glare
    if not len(pixels) or usable.mean() < 0.6:
        raise pipeline.Retake("that spot has glare or shadow, tap another one")
    seen = np.median(pixels[usable], axis=0)
    corrected = pipeline.apply_correction(seen, matrix)
    lightness, a, b = to_lab(corrected)
    if not (25 < lightness < 88 and a > 4 and -10 < b < 45):
        raise pipeline.Retake("that does not look like inner eyelid, tap another spot")
    advice = "urgent" if a < VERY_PALE_BELOW else "lab" if a < PALE_BELOW else "normal"
    return Eyelid(
        seen=tuple(int(round(v)) for v in seen),
        corrected=tuple(int(round(v)) for v in to_srgb(corrected)),
        redness=float(a),
        advice=advice,
    )
