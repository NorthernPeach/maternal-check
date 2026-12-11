"""Phone web page:  streamlit run app.py"""
import base64
import hashlib
import time

import cv2
import streamlit as st

import poster
from stripreader import anaemia, config, pipeline, questions
from stripreader.render import EYE_POINT, LIGHTS, TISSUES, simulate_eye, simulate_photo, to_jpeg

APP_NAME = "Maternal Check"  # change when the team picks a name

# Our own camera button. Streamlit's upload button can open a file picker that
# ignores the "use the camera" setting, so phones showed the gallery instead.
# The photo is shrunk to 2000 px on the phone before it is sent.
CAMERA_BUTTON = st.components.v2.component(
    "camera_button",
    html='<label><input type="file" accept="image/*" capture="environment">'
         '<span>\U0001F4F7 Take a photo</span></label>',
    css="""label { display:flex; align-items:center; justify-content:center; min-height:48px;
  border-radius:999px; background:#B8324C; color:#fff; font:700 1rem sans-serif; cursor:pointer; }
input { position:absolute; width:1px; height:1px; opacity:0; }
label:focus-within { outline:3px solid #EFB0BB; }""",
    js="""export default function({parentElement, setTriggerValue}) {
  const input = parentElement.querySelector('input');
  const text = parentElement.querySelector('span');
  const idle = text.textContent;
  input.onchange = async () => {
    const file = input.files[0];
    if (!file) return;
    text.textContent = 'Sending\u2026';
    const url = URL.createObjectURL(file);
    try {
      const photo = new Image();
      photo.src = url;
      await photo.decode();
      const scale = Math.min(1, 2000 / Math.max(photo.naturalWidth, photo.naturalHeight));
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(photo.naturalWidth * scale);
      canvas.height = Math.round(photo.naturalHeight * scale);
      const context = canvas.getContext('2d');
      context.imageSmoothingQuality = 'high';
      context.drawImage(photo, 0, 0, canvas.width, canvas.height);
      setTriggerValue('photo', canvas.toDataURL('image/jpeg', 0.92));
    } catch (error) {
      setTriggerValue('photo', 'unreadable');
    }
    URL.revokeObjectURL(url);
    input.value = '';
    text.textContent = idle;
  };
}""",
)

# A photo you can tap; reports the spot as shares of width and height.
TAP_PHOTO = st.components.v2.component(
    "tap_photo",
    html='<div class="tap"><img alt="Your photo"><span></span></div>',
    css=""".tap { position:relative; line-height:0; }
.tap img { width:100%; border-radius:14px; cursor:crosshair; touch-action:manipulation; }
.tap span { position:absolute; width:3%; aspect-ratio:1; border:2px solid #fff; border-radius:50%;
  box-shadow:0 0 4px #000; transform:translate(-50%,-50%); pointer-events:none; display:none; }""",
    js="""export default function({data, parentElement, setStateValue}) {
  const img = parentElement.querySelector('img');
  const ring = parentElement.querySelector('span');
  const place = (p) => {
    ring.style.display = p ? 'block' : 'none';
    if (p) { ring.style.left = p[0] * 100 + '%'; ring.style.top = p[1] * 100 + '%'; }
  };
  img.src = data.src;
  place(data.point);
  img.onclick = (event) => {
    const box = img.getBoundingClientRect();
    const point = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height];
    place(point);
    setStateValue('point', point);
  };
}""",
)

st.set_page_config(page_title=APP_NAME, page_icon="\U0001FA78", layout="centered")
state = st.session_state
state.setdefault("page", "home")
state.setdefault("answers", {})


def go(page):
    state.page = page


def start(check):
    state.check = check
    state.page = "questions"


def new_person():
    for key in ("strip_photo", "eyelid_photo", "check"):
        state.pop(key, None)
    state.answers = {}
    state.page = "home"


def save_answer(key):
    state.answers[key] = state[f"q_{key}"]


def question(key, label):
    # Seed the switch through its state, never through value=: in the browser a
    # changing value= makes Streamlit reset the switch to off.
    st.toggle(label, value=state.answers.get(key, False), key=f"q_{key}",
              on_change=save_answer, args=(key,))


def use_upload(check, key):
    upload = state.get(key)
    if upload is not None:
        state[f"{check}_photo"] = upload.getvalue()
        state[f"{check}_simulated"] = False


def use_camera(check, key):
    sent = state[key].photo
    if sent:
        # 'unreadable' has no comma: it becomes empty bytes and is refused below.
        state[f"{check}_photo"] = base64.b64decode(sent.partition(",")[2]) or b"unreadable"
        state[f"{check}_simulated"] = False


def use_simulation(check, draw):
    state[f"{check}_photo"] = to_jpeg(draw())
    state[f"{check}_simulated"] = True


def uploaders(check):
    camera = f"{check}_camera"
    CAMERA_BUTTON(key=camera, on_photo_change=lambda: use_camera(check, camera))
    gallery = f"{check}_gallery"
    st.file_uploader("Or choose from your gallery", type=["jpg", "jpeg", "png"], key=gallery,
                     on_change=use_upload, args=(check, gallery))
    st.caption("Your photo is sent to the computer running this app to be read. "
               "The app does not save it.")


def urgent_from_answers():
    if questions.warnings_reported(state.answers):
        st.error("**A warning sign is switched on: see a doctor urgently, "
                 "whatever the photo shows.**")


def reasons_list(reasons):
    if reasons:
        st.markdown("**Why**\n" + "".join(f"\n- {reason}" for reason in reasons))


def result_buttons(other, other_label):
    st.button("New person", on_click=new_person, type="primary", width="stretch", key="new_person")
    st.button(other_label, on_click=go, args=(other,), width="stretch", key="other_check")


def top_bar():
    st.button("‹ Home", on_click=go, args=("home",), type="tertiary", key="home")


def home_page():
    poster.heading(APP_NAME, "A quick colour check for women", mascot=96)
    st.button("Urine strip check", on_click=start, args=("strip",), type="primary",
              width="stretch", key="start_strip")
    st.button("Eyelid check (experimental)", on_click=start, args=("eyelid",),
              width="stretch", key="start_eyelid")
    st.button("Learn the signs", on_click=go, args=("learn",), width="stretch", key="start_learn")
    steps = [("Answer a few questions", "Warning signs matter even before a photo."),
             ("Place the colour card", "One card works for both checks."),
             ("Take the photo", "The card shows how the light changed the colours."),
             ("Get next steps", "Normal, a lab test, or see a doctor.")]
    poster.panel("How it works", '<div class="steps">' + "".join(
        f'<b class="n">{i}</b><div><b>{title}</b><br>{text}</div>'
        for i, (title, text) in enumerate(steps, 1)) + "</div>")
    poster.banner()


def questions_page():
    top_bar()
    poster.heading("A few questions", mascot=64)
    st.caption("Switch on everything that applies.")
    with st.container(key="panel_about"):
        poster.panel_label("About")
        question("pregnant", "Pregnant")
    with st.container(key="panel_warning"):
        poster.panel_label("Warning signs")
        for key, label in questions.WARNING_SIGNS:
            question(key, label)
    if state.check == "eyelid":
        with st.container(key="panel_feeling"):
            poster.panel_label("Lately")
            for key, label in questions.ANAEMIA_SIGNS:
                question(key, label)
    st.button("Next: photo", on_click=go, args=(state.check,), type="primary",
              width="stretch", key="to_photo")


def strip_page(layout, chart):
    top_bar()
    poster.heading("Urine strip", "Protein and glucose")
    urgent_from_answers()
    notes = config.warnings(layout, chart)
    if notes:
        st.warning("Test setup. " + " ".join(notes))
    st.markdown("Lay the strip in the STRIP box with its top edge on the dark line. "
                "Turn the flash off, hold the phone flat above, with the whole card in the picture.")
    uploaders("strip")

    photo = state.get("strip_photo")
    if photo:
        strip_result(photo, layout, chart)

    with st.expander("No card yet? Try a simulated photo"):
        st.caption("These are computer drawings, not real tests.")
        st.select_slider("Protein", [lv["label"] for lv in chart["analytes"]["protein"]],
                         key="sim_protein")
        st.select_slider("Glucose", [lv["label"] for lv in chart["analytes"]["glucose"]],
                         key="sim_glucose")
        st.radio("Light", list(LIGHTS), horizontal=True, index=1, key="sim_light")
        st.button("Read this simulated photo", key="sim_strip", on_click=use_simulation,
                  args=("strip", lambda: simulate_photo(
                      layout, chart, state.sim_protein, state.sim_glucose, state.sim_light)))


def strip_result(photo, layout, chart):
    if state.get("strip_simulated"):
        st.info("Simulated photo (a drawing).")
    began = time.perf_counter()
    with st.spinner("Reading…"):
        result = pipeline.analyze_bytes(photo, layout, chart)
    seconds = time.perf_counter() - began

    if not result.ok:
        st.error(f"### Retake: {result.problem}")
        if pipeline.decode(photo) is not None:
            st.image(photo, width="stretch")
    else:
        advice, reasons = questions.combine("strip", result.advice, state.answers)
        poster.verdict(advice, pipeline.ADVICE[advice])
        st.markdown("**Screening only, not a diagnosis.**")
        reasons_list(reasons)
        columns = st.columns(len(result.readings))
        for column, (analyte, reading) in zip(columns, result.readings.items()):
            column.markdown(f"**{analyte.capitalize()}**: {reading.level}")
            column.markdown(poster.swatch(reading.seen, "camera")
                            + poster.swatch(reading.corrected, "corrected"),
                            unsafe_allow_html=True)
        st.caption("A normal strip does not rule out a problem. Keep antenatal appointments "
                   "and blood pressure checks.")

    if result.card is not None:
        with st.expander("What the card did"):
            st.image(photo, width="stretch", caption="The photo")
            st.image(pipeline.outline(result.card, layout), width="stretch",
                     caption="Card flattened; pink boxes show where colour is read")
            if result.corrected is not None:
                st.image(result.corrected, width="stretch", caption="After colour correction")
                st.caption(f"Colour error left on the gray squares: {result.gray_error:.1f} "
                           f"(limit {pipeline.MAX_GRAY_ERROR:.0f}). Read in {seconds:.1f} s.")
    if result.ok:
        result_buttons("eyelid", "Also check the eyelid")


def eyelid_page(layout):
    top_bar()
    poster.heading("Eyelid check", "Anaemia, experimental")
    urgent_from_answers()
    st.warning("Experimental demo. The colour cut-offs are made up for illustration and have "
               "not been tested on patients. It cannot diagnose or rule out anaemia.")
    st.markdown("Pull the lower eyelid down. Frame it together with the whole card, "
                "the card flat and facing the phone.")
    uploaders("eyelid")

    photo = state.get("eyelid_photo")
    if photo:
        eyelid_result(photo, layout)

    with st.expander("No card yet? Try a simulated eye"):
        st.caption("These are drawings, not photos of real people.")
        st.radio("Eyelid", list(TISSUES), horizontal=True, key="sim_tissue")
        st.radio("Light", list(LIGHTS), horizontal=True, index=1, key="sim_eye_light")
        st.button("Read this simulated eye", key="sim_eye", on_click=use_simulation,
                  args=("eyelid", lambda: simulate_eye(layout, state.sim_tissue,
                                                       state.sim_eye_light)))


def eyelid_result(photo, layout):
    simulated = state.get("eyelid_simulated")
    image = pipeline.decode(photo)
    if image is None:
        st.error("### Retake: this file is not a JPEG or PNG photo")
        return
    try:
        correction = anaemia.card_correction(image, layout)
    except pipeline.Retake as problem:
        st.error(f"### Retake: {problem}")
        st.image(photo, width="stretch")
        return

    if simulated:
        st.info("Simulated eye (a drawing).")
    st.markdown("**Tap the middle of the pink inner lower eyelid.**")
    scale = min(1.0, 1100 / image.shape[1])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    source = "data:image/jpeg;base64," + base64.b64encode(to_jpeg(small, 85)).decode()
    start_point = list(EYE_POINT) if simulated else None
    tapped = TAP_PHOTO(key="tap_" + hashlib.sha1(photo).hexdigest()[:12],
                       data={"src": source, "point": start_point},
                       on_point_change=lambda: None)
    point = getattr(tapped, "point", None) or start_point
    if not point:
        return

    try:
        eyelid = anaemia.read_spot(image, correction, point)
    except pipeline.Retake as problem:
        st.warning(str(problem).capitalize() + ".")
        return
    advice, reasons = questions.combine("eyelid", eyelid.advice, state.answers)
    poster.verdict(advice, *anaemia.ADVICE[advice])
    st.markdown("**Experimental. Screening only, not a diagnosis.**")
    if eyelid.advice != "normal":
        reasons.insert(0, "The inner eyelid looks paler than the demo cut-off.")
    reasons_list(reasons)
    st.markdown(poster.swatch(eyelid.seen, "camera") + poster.swatch(eyelid.corrected, "corrected"),
                unsafe_allow_html=True)
    st.caption(f"Redness (a*): {eyelid.redness:.1f}. The cut-offs ({anaemia.PALE_BELOW:.0f} and "
               f"{anaemia.VERY_PALE_BELOW:.0f}) are placeholders, not clinically validated.")
    result_buttons("strip", "Also check a urine strip")


def learn_page():
    top_bar()
    strip_tab, anaemia_tab = st.tabs(["In pregnancy", "Anaemia"])
    with strip_tab:
        poster.heading("Know the signs", "Urine test in pregnancy", mascot=72)
        poster.panel("What the strip looks for", poster.bullets([
            "<b>Protein</b> in urine can be a sign of pre-eclampsia, a blood pressure "
            "problem of pregnancy",
            "<b>Glucose</b> in urine can be a sign of diabetes in pregnancy",
            "A strip cannot tell on its own: a clinician confirms",
        ]))
        poster.panel("Get help now",
                     "In pregnancy, see a doctor at once for severe headache, blurred vision, "
                     "pain under the ribs, or sudden swelling of the face or hands.", "help")
    with anaemia_tab:
        learn_anaemia()


def learn_anaemia():
    poster.heading("Anaemia", "What to know and what to watch for")
    poster.panel("What is anaemia?",
                 "Your blood has too few healthy red cells, or too little haemoglobin, "
                 "to carry enough oxygen around your body.")
    poster.panel("The difference", '<div class="cells">'
                 f'<div><span style="background:#D5E0A6">Healthy blood</span>{poster.blood_cells(False)}'
                 'Plenty of red cells carry oxygen well.</div>'
                 f'<div><span style="background:#EFB0BB">Anaemic blood</span>{poster.blood_cells(True)}'
                 'Fewer or paler cells carry less oxygen.</div></div>')
    poster.panel("Causes", poster.bullets([
        "Not enough iron in food, or the body not absorbing it",
        "Blood loss, including heavy periods",
        "Pregnancy",
        "Too little folate or vitamin B12",
        "Long-term illness, and infections such as malaria or hookworm",
        "Inherited conditions such as thalassaemia or sickle cell disease",
    ]), "pink")
    poster.panel("Symptoms", poster.bullets([
        "Tiredness and weakness", "Pale skin or pale inner eyelids", "Shortness of breath",
        "Dizziness or headache", "Cold hands and feet", "Fast heartbeat",
    ]) + "<p><i>Mild anaemia may cause no symptoms at all.</i></p>")
    poster.panel("Iron-rich foods", '<div class="chips">' + "".join(
        f"<div>{food}</div>" for food in (
            "🍲 Lentils and beans", "🥩 Red meat", "🐟 Fish and poultry",
            "🥬 Dark leafy greens", "🥜 Tofu, nuts and seeds", "🥣 Iron-fortified cereal",
        )) + "</div>", "sage")
    poster.panel("Prevention and tips", poster.bullets([
        "Eat iron-rich foods regularly",
        "Add vitamin C (citrus, tomato, peppers) to help absorb iron",
        "Drink tea and coffee between meals, not with them",
        "Take iron tablets only if a doctor or nurse advises it",
        "Get checked, especially in pregnancy or with heavy periods",
    ]), "lilac")
    poster.panel("Get help now",
                 "See a doctor urgently if you faint, have chest pain, "
                 "or are breathless while resting.", "help")
    poster.banner()
    st.caption("General information, not medical advice. Only a blood test can confirm "
               "anaemia and a clinician can find its cause.")


poster.style()
poster.notice("Screening only. Not a medical device and not a diagnosis.")
layout, chart = config.load_layout(), config.load_chart()
{
    "home": home_page,
    "questions": questions_page,
    "strip": lambda: strip_page(layout, chart),
    "eyelid": lambda: eyelid_page(layout),
    "learn": learn_page,
}[state.page]()
