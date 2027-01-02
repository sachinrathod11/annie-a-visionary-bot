"""Run with: python -m streamlit run vision_app.py"""
import json

import streamlit as st

from visual_memory.answers import answer
from visual_memory.config import EMBEDDING_ID, LLM_MODEL, MEMORY_DIR, LLM_BACKEND
from visual_memory.encoder import load_image
from visual_memory.jobs import Generation, executor, get_encoder, prepare_encoder, remember
from visual_memory.learning import train
from visual_memory.retrieval import search
from visual_memory.store import MemoryStore

st.set_page_config(page_title="Annie · Visual Memory", page_icon="👁️", layout="wide")


@st.cache_resource
def encoder():
    return get_encoder()


@st.fragment(run_every=.5)
def observation_status():
    future = st.session_state.get("observation_future")
    if future is None:
        return
    if not future.done():
        st.info("Preparing visual memory in the background. You can continue using the interface.")
    else:
        try:
            row, created, elapsed = future.result()
            st.success(f"{'Saved' if created else 'Skipped duplicate'} · {row['id']} · {elapsed:.0f} ms")
        except Exception as error:
            st.error(str(error))


@st.fragment(run_every=.5)
def answer_status():
    saved = st.session_state.get("search_result")
    if saved is None or saved.get("generation") is None:
        return
    text, error, done = saved["generation"].snapshot()
    st.write(text or "Generating an explanation; retrieved evidence is available below…")
    if error:
        st.warning("Language generation unavailable; image retrieval still works. " + error)


@st.fragment(run_every=.5)
def warmup_status():
    future = st.session_state.get("warmup_future")
    if future:
        if not future.done():
            st.info("Preparing CLIP weights… First use may download the model.")
        else:
            try:
                device = future.result()
                st.success(f"Memory encoder ready ({device})")
            except Exception as error:
                st.error(str(error))


def run():
    st.title("Annie · Visual Memory")
    st.caption("Remember an observation. Find it later. Check the evidence.")
    with st.sidebar:
        st.header("Memory settings")
        directory = st.text_input("Memory folder", value=MEMORY_DIR)
        model = st.text_input("Language model", value=LLM_MODEL)
        backend = st.selectbox("Language backend", ["ollama", "openai"],
                               index=0 if LLM_BACKEND == "ollama" else 1)
        st.caption("RTX 3050 profile: small detector and CLIP; larger scene models run only on request. "
                   "Set model to bot_annie to keep the original Mistral persona.")
        future = st.session_state.get("warmup_future")
        if st.button("Prepare memory encoder", disabled=future is not None and not future.done()):
            st.session_state.warmup_future = executor().submit(prepare_encoder)
        warmup_status()
        st.caption("Location is a manual label. Image matches are candidates, not proof of identity.")
    store = MemoryStore(directory)
    # Scope state to the selected database, preventing feedback from crossing stores.
    store_key = str(store.root)
    if st.session_state.get("store_key") != store_key:
        st.session_state.store_key = store_key
        st.session_state.pop("search_result", None)

    observe, recall, improve, live = st.tabs(["Observe", "Recall", "Feedback & learning", "Live robot"])
    with observe:
        st.subheader("Save what Annie sees")
        location = st.text_input("Location label", value="Study area")
        note = st.text_input("Optional factual note", placeholder="A bottle beside my laptop")
        source = st.radio("Image source", ["Upload image", "Laptop camera"], horizontal=True)
        uploaded = (st.file_uploader("Choose an observation", type=["jpg", "jpeg", "png"])
                    if source == "Upload image" else st.camera_input("Capture an observation"))
        if uploaded is not None:
            st.image(uploaded, width=500)
        force = st.checkbox("Save even if recently seen", value=False)
        pending = st.session_state.get("observation_future")
        if st.button("Remember observation", disabled=uploaded is None or (pending is not None and not pending.done()), type="primary"):
            try:
                image = load_image(uploaded)
                st.session_state.observation_future = executor().submit(
                    remember, directory, image, location, note, force)
            except Exception as error:
                st.error(f"Observation could not be saved: {error}")
        observation_status()
        st.markdown("**Recent observations**")
        for row in store.list(limit=8):
            with st.expander(f"{row['observed_at']} · {row['location']} · {row['id'][:8]}"):
                st.image(str(store.root / row["image_path"]), width=400)
                st.text(row["note"] or "No user note")
                confirm = st.checkbox("Confirm deleting this observation and its crops", key="confirm-"+row["id"])
                if st.button("Delete observation", key="delete-"+row["id"], disabled=not confirm):
                    store.delete(row["id"])
                    st.session_state.pop("search_result", None)
                    st.rerun()
        with st.expander("Image cleanup"):
            days = st.number_input("Remove observations older than this many days", min_value=1, value=30)
            st.caption(f"{store.prune(int(days), dry_run=True)} observations currently qualify. "
                       "Event logs remain; deleted image links and ratings are removed.")
            confirm_cleanup = st.checkbox("Confirm deleting old observations")
            if st.button("Clean up old images", disabled=not confirm_cleanup):
                store.prune(int(days))
                st.session_state.pop("search_result", None)
                st.rerun()
        st.caption("For periodic capture, run python -m visual_memory.capture --location 'Study area' locally.")

    with recall:
        st.subheader("Ask about previous observations")
        with st.form("recall"):
            question = st.text_input("Question", placeholder="Have you seen a red bottle?")
            places = store.locations(EMBEDDING_ID)
            place = st.selectbox("Restrict to location", ["All locations", *places])
            threshold = st.slider("Minimum visual similarity", 0.0, 0.5, 0.20, 0.01)
            use_feedback = st.checkbox("Use trained ranking when available", value=True)
            use_llm = st.checkbox("Ask language model to summarize evidence", value=True)
            candidates = st.checkbox("Include uncertain candidates below the visual threshold", value=False)
            existing = st.session_state.get("search_result", {}).get("generation")
            submit = st.form_submit_button("Search memories", type="primary",
                disabled=existing is not None and not existing.snapshot()[2])
        st.caption("Similarity is not a probability. Calibrate the threshold on your own images.")
        if submit:
            try:
                with st.spinner("Retrieving observations…"):
                    results = search(store, encoder(), question, min_similarity=threshold,
                                     location=None if place == "All locations" else place,
                                     use_feedback=use_feedback, include_candidates=candidates)
                st.session_state.search_result = {
                    "question": question, "results": results,
                    "generation": Generation(answer, question, [r for r in results if r["qualified"]],
                                             model=model, backend=backend) if use_llm else None,
                }
            except Exception as error:
                st.error(f"Search failed: {error}")
        saved = st.session_state.get("search_result")
        if saved:
            st.markdown(f"**Question:** {saved['question']}")
            answer_status()
            if not saved["results"]:
                st.info("No observations passed the threshold. This does not mean the object was never seen.")
            for row in saved["results"]:
                with st.container(border=True):
                    left, right = st.columns([1, 2])
                    left.image(str(store.root / row["image_path"]))
                    with right:
                        st.write(f"**Possible match · {row['location']}**")
                        if not row.get("qualified", True):
                            st.warning("Unverified candidate below threshold; excluded from the language answer.")
                        st.caption("Evidence source: " + ", ".join(row.get("match_sources", ["image"])))
                        st.text(f"Observed: {row['observed_at']}\nEvidence ID: {row['id']}")
                        st.write(row["note"] or "No description supplied. Check the saved image.")
                        metadata = json.loads(row.get("metadata", "{}"))
                        if metadata:
                            with st.expander("Perception / robot evidence"):
                                st.json(metadata)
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
    with live:
        from robotics.dashboard import render_live
        render_live(directory)


run()
