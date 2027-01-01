"""Run with: python -m streamlit run vision_app.py"""
import json

import streamlit as st

from visual_memory.answers import answer
from visual_memory.config import EMBEDDING_ID, LLM_MODEL, MEMORY_DIR
from visual_memory.encoder import ClipEncoder, load_image
from visual_memory.learning import train
from visual_memory.retrieval import search
from visual_memory.store import MemoryStore

st.set_page_config(page_title="Annie · Visual Memory", page_icon="👁️", layout="wide")


@st.cache_resource
def encoder():
    return ClipEncoder()


def run():
    st.title("Annie · Visual Memory")
    st.caption("Remember an observation. Find it later. Check the evidence.")
    with st.sidebar:
        st.header("Memory settings")
        directory = st.text_input("Memory folder", value=MEMORY_DIR)
        model = st.text_input("Existing Ollama model", value=LLM_MODEL)
        st.caption("Uses the original Mistral-based Annie model. No speech or motors are required here.")
        st.caption("Location is a manual label. Image matches are candidates, not proof of identity.")
    store = MemoryStore(directory)
    # Scope state to the selected database, preventing feedback from crossing stores.
    store_key = str(store.root)
    if st.session_state.get("store_key") != store_key:
        st.session_state.store_key = store_key
        st.session_state.pop("search_result", None)

    observe, recall, improve = st.tabs(["Observe", "Recall", "Feedback & learning"])
    with observe:
        st.subheader("Save what Annie sees")
        location = st.text_input("Location label", value="Study area")
        note = st.text_input("Optional factual note", placeholder="A bottle beside my laptop")
        source = st.radio("Image source", ["Upload image", "Laptop camera"], horizontal=True)
        uploaded = (st.file_uploader("Choose an observation", type=["jpg", "jpeg", "png"])
                    if source == "Upload image" else st.camera_input("Capture an observation"))
        if uploaded is not None:
            st.image(uploaded, width=500)
        if st.button("Remember observation", disabled=uploaded is None, type="primary"):
            try:
                with st.spinner("Encoding and saving image; first use downloads CLIP weights…"):
                    image = load_image(uploaded)
                    enc = encoder()
                    row, created = store.add(image, enc.image(image), enc.model_id, location, note)
                if created:
                    st.success(f"Saved {row['id']} at {row['observed_at']}")
                else:
                    st.info("Skipped a recent duplicate at the same location.")
            except Exception as error:
                st.error(f"Observation could not be saved: {error}")
        st.markdown("**Recent observations**")
        for row in store.list(limit=8):
            with st.expander(f"{row['observed_at']} · {row['location']} · {row['id'][:8]}"):
                st.image(str(store.root / row["image_path"]), width=400)
                st.text(row["note"] or "No user note")
        st.caption("For periodic capture, run python -m visual_memory.capture --location 'Study area' locally.")

    with recall:
        st.subheader("Ask about previous observations")
        with st.form("recall"):
            question = st.text_input("Question", placeholder="Have you seen a red bottle?")
            places = sorted({row["location"] for row in store.list(model_id=EMBEDDING_ID)})
            place = st.selectbox("Restrict to location", ["All locations", *places])
            threshold = st.slider("Minimum visual similarity", 0.0, 0.5, 0.20, 0.01)
            use_feedback = st.checkbox("Use trained ranking when available", value=True)
            use_llm = st.checkbox("Ask Annie's Ollama model to summarize evidence", value=True)
            submit = st.form_submit_button("Search memories", type="primary")
        st.caption("Similarity is not a probability. Calibrate the threshold on your own images.")
        if submit:
            try:
                with st.spinner("Retrieving observations…"):
                    results = search(store, encoder(), question, min_similarity=threshold,
                                     location=None if place == "All locations" else place,
                                     use_feedback=use_feedback)
                text, llm_error = "", None
                if use_llm:
                    try:
                        with st.spinner("Annie is reading the retrieved records…"):
                            text = answer(question, results, model=model)
                    except Exception as error:
                        llm_error = str(error)
                st.session_state.search_result = {
                    "question": question, "results": results, "text": text, "error": llm_error,
                }
            except Exception as error:
                st.error(f"Search failed: {error}")
        saved = st.session_state.get("search_result")
        if saved:
            st.markdown(f"**Question:** {saved['question']}")
            if saved["error"]:
                st.warning("Ollama was unavailable. Retrieved evidence is still shown below. "
                           "Check that Ollama is running and the configured Annie model exists.")
                with st.expander("Ollama error"):
                    st.text(saved["error"])
            if saved["text"]:
                st.write(saved["text"])
            if not saved["results"]:
                st.info("No observations passed the threshold. This does not mean the object was never seen.")
            for row in saved["results"]:
                with st.container(border=True):
                    left, right = st.columns([1, 2])
                    left.image(str(store.root / row["image_path"]))
                    with right:
                        st.write(f"**Possible match · {row['location']}**")
                        st.text(f"Observed: {row['observed_at']}\nEvidence ID: {row['id']}")
                        st.write(row["note"] or "No description supplied. Check the saved image.")
                        st.caption(f"Visual similarity: {row['similarity']:.3f} · Ranking score: {row['score']:.3f}")
                        with st.form(f"rate-{row['id']}"):
                            rating = st.radio("How relevant is this observation?", [0, 1, 2],
                                              format_func=lambda n: ["Wrong", "Partial", "Correct"][n],
                                              index=None, horizontal=True)
                            if st.form_submit_button("Save feedback"):
                                if rating is None:
                                    st.warning("Choose a rating first.")
                                else:
                                    store.rate(saved["question"], row["id"], row["features"],
                                               rating, EMBEDDING_ID)
                                    st.success("Feedback saved. Re-rating replaces your earlier rating.")

    with improve:
        st.subheader("Learn from retrieval mistakes")
        ratings = store.feedback(EMBEDDING_ID)
        st.metric("Rated question–observation pairs", len(ratings))
        st.write("Rate results in Recall. Ridge regression predicts relevance from visual similarity, "
                 "note overlap, and location overlap. Training updates retrieval ranking; "
                 "the LLM weights remain the same.")
        st.caption("Minimum: 12 ratings, 3 distinct questions, and 2 different rating values. "
                   "With at least 5 questions, evaluation holds out entire questions.")
        if st.button("Train retrieval ranking"):
            try:
                report = train(store, EMBEDDING_ID)
                st.success("Ranking model trained and saved.")
            except ValueError as error:
                st.warning(str(error))
        report = store.ranker(EMBEDDING_ID)
        if report:
            st.json(report)
            st.caption("Lower held-out rating error is better. Results may worsen; "
                       "toggle learned ranking off in Recall to compare. This is not a navigation metric.")
        st.download_button("Download feedback JSON", json.dumps(ratings, indent=2),
                           file_name="annie-feedback.json", mime="application/json")


run()
