"""Loads the two files Person 2 owns: the card layout and the strip chart."""
import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
LAYOUT_PATH = CONFIG_DIR / "card_layout.json"
CHART_PATH = CONFIG_DIR / "strip_chart.json"


def load_layout(path=LAYOUT_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_chart(path=CHART_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    if path.exists():
        path.with_suffix(".json.bak").write_bytes(path.read_bytes())
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def placeholders(layout, chart):
    """What is still made up rather than measured."""
    missing = []
    if layout.get("placeholder"):
        missing.append("card reference colours")
    if any(not lv.get("measured") for levels in chart["analytes"].values() for lv in levels):
        missing.append("strip chart colours")
    return missing


def warnings(layout, chart):
    """Everything that stops these results being real test results."""
    notes = []
    missing = placeholders(layout, chart)
    if missing:
        notes.append(f"Not calibrated yet: {' and '.join(missing)}.")
    if chart.get("mock"):
        notes.append("The strip chart is for printed MOCK strips, not real test strips.")
    return notes
