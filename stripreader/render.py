"""Draws the placeholder card, and simulated photos for testing without one."""
import cv2
import numpy as np

from .color import to_linear, to_srgb

LIGHTS = {
    "daylight": (1.0, 1.0, 1.0),
    "lamp": (1.0, 0.78, 0.52),
    "shade": (0.68, 0.84, 1.0),
}


def draw_card(layout, px_per_mm, guides=True):
    """The card as an RGB image. guides marks where the strip lies."""
    s = px_per_mm
    width, height = (int(round(v * s)) for v in layout["card_mm"])
    card = np.full((height, width, 3), 255, np.uint8)
    spec = layout["aruco"]
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    side = int(round(spec["marker_mm"] * s))
    for marker_id, (x, y) in spec["markers"].items():
        marker = cv2.aruco.generateImageMarker(dictionary, int(marker_id), side)
        x0, y0 = int(round(x * s)), int(round(y * s))
        card[y0:y0 + side, x0:x0 + side] = marker[..., None]
    for patch in layout["patches"]:
        x0, y0 = int(round(patch["x"] * s)), int(round(patch["y"] * s))
        n = int(round(patch["size"] * s))
        card[y0:y0 + n, x0:x0 + n] = patch["rgb"]
    if guides:
        x, y, w, h = (int(round(v * s)) for v in layout["strip"]["box"])
        line = max(1, int(s * 0.2))
        cv2.rectangle(card, (x, y), (x + w, y + h), (120, 120, 120), line)
        cv2.line(card, (x, y), (x + w, y), (20, 20, 20), line * 2)
        for analyte, pad in layout["pads"].items():
            centre = int((pad["y"] + pad["size"] / 2) * s)
            cv2.line(card, (x - int(1.2 * s), centre), (x, centre), (20, 20, 20), line)
            cv2.putText(card, analyte[0].upper(), (x - int(2.8 * s), centre + int(0.7 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, s * 0.065, (20, 20, 20), line, cv2.LINE_AA)
    return card


def simulate_photo(layout, chart, protein, glucose, light="daylight", seed=1, strip=True):
    """A drawn (not photographed) scene: card plus strip at given levels."""
    s = 20
    card = draw_card(layout, s)
    if strip:
        info = layout["strip"]
        x0, x1 = int(info["x"] * s), int((info["x"] + info["width"]) * s)
        y0, y1 = int(info["y"] * s), int((info["y"] + info["length"]) * s)
        card[y0:y1, x0:x1] = (238, 238, 236)
        for analyte, label in (("protein", protein), ("glucose", glucose)):
            pad = layout["pads"][analyte]
            colour = next(lv["rgb"] for lv in chart["analytes"][analyte] if lv["label"] == label)
            a, b = int(pad["x"] * s), int((pad["x"] + pad["size"]) * s)
            c, d = int(pad["y"] * s), int((pad["y"] + pad["size"]) * s)
            card[c:d, a:b] = colour
    return shoot(card, light, seed)


def shoot(card, light="daylight", seed=1):
    """A simulated camera: the card on a table, slightly tilted, under a light."""
    # Shrink first so the warp does not alias.
    shrink = 1200 / card.shape[1]
    small = cv2.resize(card, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    target = np.float32([[230, 280], [1380, 255], [1400, 985], [210, 960]])
    matrix = cv2.getPerspectiveTransform(source, target)
    photo = np.full((1200, 1600, 3), (150, 128, 108), np.uint8)
    cv2.warpPerspective(small, matrix, (1600, 1200), dst=photo,
                        borderMode=cv2.BORDER_TRANSPARENT)
    return _light(photo, light, seed)


TISSUES = {"pink": (188, 82, 88), "paler": (205, 135, 135), "very pale": (218, 178, 170)}
EYE_POINT = (800 / 1600, 422 / 1200)  # the inner eyelid in every simulated eye


def simulate_eye(layout, tissue, light="daylight", seed=1):
    """A drawn eye with its lower eyelid pulled down, above the card."""
    photo = np.full((1200, 1600, 3), (196, 146, 120), np.uint8)  # skin
    cv2.ellipse(photo, (800, 330), (330, 130), 0, 0, 360, TISSUES[tissue], -1)
    cv2.ellipse(photo, (800, 270), (310, 115), 0, 0, 360, (222, 216, 212), -1)
    cv2.circle(photo, (800, 258), 96, (98, 62, 42), -1)
    cv2.circle(photo, (800, 258), 42, (24, 18, 16), -1)
    card = cv2.resize(draw_card(layout, 20), (900, 568), interpolation=cv2.INTER_AREA)
    photo[560:1128, 350:1250] = card
    return _light(photo, light, seed)


def _light(photo, light, seed):
    linear = to_linear(photo) * np.array(LIGHTS[light]) * 0.85 + 0.004
    noise = np.random.default_rng(seed).normal(0, 1.2, photo.shape)
    return np.clip(to_srgb(linear) + noise, 0, 255).astype(np.uint8)


def to_jpeg(rgb, quality=92):
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode the image")
    return data.tobytes()
