"""The questions asked before a photo, and how answers change the advice.

These rules are a draft: confirm them with a clinician.
"""
from . import pipeline

# (key, label). Any warning sign means urgent, whatever the photo shows.
WARNING_SIGNS = [
    ("headache", "Severe headache or blurred vision"),
    ("rib_pain", "Pain under the ribs"),
    ("swelling", "Sudden swelling of the face or hands"),
    ("fainting", "Fainting, chest pain, or breathless at rest"),
]
# These only change the eyelid (anaemia) check.
ANAEMIA_SIGNS = [
    ("tired", "Unusually tired or weak"),
    ("dizzy", "Often dizzy"),
    ("periods", "Heavy periods"),
]


def warnings_reported(answers):
    return [label.lower() for key, label in WARNING_SIGNS if answers.get(key)]


def combine(check, advice, answers):
    """Photo advice plus answers -> (advice, reasons). check: 'strip' or 'eyelid'."""
    reasons = []
    signs = warnings_reported(answers)
    if signs:
        advice = pipeline.worst(advice, "urgent")
        reasons.append(f"Warning sign reported: {'; '.join(signs)}.")
    if check == "eyelid":
        if answers.get("pregnant"):
            advice = pipeline.worst(advice, "lab")
            reasons.append("Pregnancy: haemoglobin should be checked by a blood test.")
        symptoms = [label.lower() for key, label in ANAEMIA_SIGNS if answers.get(key)]
        if symptoms:
            advice = pipeline.worst(advice, "lab")
            reasons.append(f"Reported: {'; '.join(symptoms)}.")
    return advice, reasons
