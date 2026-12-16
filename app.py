"""Your app.2    Run: streamlit run app.py"""
import hmac
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")

st.set_page_config(page_title="Smart Bin")


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


def try_page(model):
    st.header("What material is this?")
    st.write("Photograph one item at a time. Keep it in focus and fill the frame.")
    source = st.radio("Photo", ["Upload", "Camera"], horizontal=True)
    if source == "Upload":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a photo")
    if file is None:
        return
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")        # phone photos: put them upright
    probabilities = predict(model, [image])[0].tolist()
    best = max(range(len(CLASSES)), key=lambda i: probabilities[i])
    left, right = st.columns(2)
    left.image(image)
    right.metric("Predicted material", CLASSES[best].capitalize())
    right.caption(f"Model score {probabilities[best]:.0%}")
    runner_up = sorted(range(len(CLASSES)), key=probabilities.__getitem__)[-2]
    if probabilities[best] - probabilities[runner_up] < 0.15:
        right.info(f"{CLASSES[runner_up].capitalize()} scored close behind. Try a second angle.")
    right.bar_chart(pd.Series(probabilities, index=CLASSES), horizontal=True)


def about_page():
    st.header("How we built it")
    st.write("The baseline uses MobileNetV3 Small with ImageNet weights. "
             "Its new output layer learns five material scores from the course photos.")
    st.write("All runs use 400 training photos and the same 100 validation photos "
             "(20 per material). The baseline classified 66 correctly. In the second run, "
             "we fine-tuned the last four feature blocks and the classifier, using random "
             "crops, flips and lighting changes. The best checkpoint, at epoch 3, "
             "classified 73 validation photos correctly.")
    st.write("We then fine-tuned the whole network and compared one photo with an average "
             "of four views. Epoch 7 scored 79/100 with one view and 74/100 with four. "
             "That experiment favored the single view.")
    st.write("We also fitted a second classifier on texture patterns from the same 400 training "
             "photos. On one saved checkpoint, averaging its material scores with MobileNet's "
             "raised validation accuracy from 77/100 to 80/100.")
    st.caption("If the top two scores differ by less than 15 percentage points, "
               "the app suggests another angle. This is a display rule, not a measured error rate.")


# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("Smart Bin")
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("Run python train.py to train the classifier and enable photo predictions.")

try_tab, about_tab, submit_tab = st.tabs(["Try it", "About", "Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page()
with submit_tab:
    submit_page(model, version)
