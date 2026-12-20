
"""Streamlit front-end. Run with: streamlit run app.py"""

import streamlit as st

from src.config import NOT_FOUND_MESSAGE
from src.exceptions import (
    EmptyKnowledgeBaseError,
    MissingAPIKeyError,
    NoRelevantDocumentsError,
    RAGError,
    redact
)
from src.pipeline import RAGPipeline


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Document Q&A (RAG)",
    page_icon="📄",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

.answer-box {
    border-left: 4px solid #4F46E5;
    padding: .8rem 1rem;
    border-radius: 6px;
    background: rgba(79,70,229,.07);
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD RAG PIPELINE ----------------

@st.cache_resource(show_spinner="Starting the RAG engine...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline.from_settings()


try:
    pipeline = load_pipeline()

except MissingAPIKeyError as exc:
    st.title("📄 Document Q&A")
    st.error(str(exc))

    st.code(
        "copy .env.example .env\n"
        "# Then edit .env and set GOOGLE_API_KEY",
        language="bash"
    )

    st.stop()

except RAGError as exc:
    st.error(f"Could not start the application: {exc}")
    st.stop()


# ---------------- SESSION STATE ----------------

st.session_state.setdefault("history", [])
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("flash", None)


# ---------------- SIDEBAR SETTINGS ----------------

with st.sidebar:

    st.header("⚙️ Settings")

    chunk_size = st.slider(
        "Chunk size (characters)",
        200, 3000,
        pipeline.settings.chunk_size,
        100
    )

    chunk_overlap = st.slider(
        "Chunk overlap (characters)",
        0, 500,
        min(pipeline.settings.chunk_overlap, 500),
        25
    )

    top_k = st.slider(
        "Top-k retrieved chunks",
        1, 10,
        pipeline.settings.top_k
    )

    st.caption(
        "Chunk settings apply to files processed from now on."
    )

    st.divider()

    # Clear chat history

    if st.button("🧹 Clear chat", use_container_width=True):

        st.session_state["history"] = []
        st.rerun()

    # Reset knowledge base

    confirm = st.checkbox("I want to delete all documents")

    if st.button(
        "🗑️ Reset knowledge base",
        use_container_width=True,
        disabled=not confirm
    ):

        try:
            pipeline.reset()

            st.session_state["history"] = []
            st.session_state["uploader_key"] += 1

            st.session_state["flash"] = (
                "Knowledge base reset. All documents were removed."
            )

            st.rerun()

        except RAGError as exc:
            st.error(str(exc))


# ---------------- MAIN TITLE ----------------

st.title("📄 Document-Based Question Answering")

st.write(
    "Upload PDF or TXT files, process them, then ask questions. "
    "Answers come **only** from your documents and show the source file and page."
)

if st.session_state["flash"]:
    st.success(st.session_state.pop("flash"))


# ---------------- UPLOAD DOCUMENTS ----------------

st.subheader("1. Upload documents")

uploaded_files = st.file_uploader(
    "Choose PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state['uploader_key']}"
)


# ---------------- PROCESS DOCUMENTS ----------------

if st.button("⚙️ Process Documents", type="primary"):

    if not uploaded_files:

        st.warning("Please choose at least one file first.")

    elif chunk_overlap >= chunk_size:

        st.warning(
            "Chunk overlap must be smaller than chunk size."
        )

    else:

        progress = st.progress(0.0)

        for i, file in enumerate(uploaded_files, start=1):

            with st.spinner(
                f"Processing {file.name}..."
            ):

                try:

                    result = pipeline.ingest_file(
                        file.name,
                        file.getvalue(),
                        chunk_size,
                        chunk_overlap
                    )

                    if result.status == "skipped":

                        st.info(
                            f"{file.name}: Already in knowledge base - skipped."
                        )

                    else:

                        st.success(
                            f"{file.name}: {result.pages} page(s) "
                            f"-> {result.chunks} chunks stored."
                        )

                except RAGError as exc:

                    st.error(f"{file.name}: {exc}")

                except Exception as exc:

                    st.error(
                        f"{file.name}: Unexpected error - "
                        f"{redact(str(exc))}"
                    )

            progress.progress(i / len(uploaded_files))


# ---------------- KNOWLEDGE BASE ----------------

st.subheader("Knowledge base")

try:

    documents = pipeline.list_documents()

except RAGError as exc:

    documents = []
    st.error(str(exc))


if documents:

    for doc in documents:

        st.markdown(
            f"- 📎 **{doc['name']}** "
            f"({doc['file_type'].upper()}, "
            f"{doc['chunks']} chunks)"
        )

else:

    st.info("No documents processed yet.")


# ---------------- ASK QUESTIONS ----------------

st.subheader("2. Ask a question")

with st.form("ask_form", clear_on_submit=True):

    question = st.text_input(
        "Your question",
        placeholder="e.g. What is the warranty period?"
    )

    asked = st.form_submit_button(
        "Ask Question",
        type="primary"
    )


if asked:

    if not question.strip():

        st.warning("Please enter a question first.")

    else:

        try:

            with st.spinner(
                "Searching your documents and generating an answer..."
            ):

                result = pipeline.ask(
                    question.strip(),
                    top_k
                )

            st.session_state["history"].append({
                "question": question.strip(),
                "result": result
            })

        except (
            EmptyKnowledgeBaseError,
            NoRelevantDocumentsError
        ) as exc:

            st.warning(
                f"{exc}\n\n{NOT_FOUND_MESSAGE}"
            )

        except RAGError as exc:

            st.error(str(exc))

        except Exception as exc:

            st.error(
                f"Unexpected error - {redact(str(exc))}"
            )


# ---------------- DISPLAY ANSWERS AND SOURCES ----------------

st.subheader("3. Answers and citations")

for entry in reversed(st.session_state["history"]):

    result = entry["result"]

    st.markdown(
        f"**🙋 {entry['question']}**"
    )

    st.markdown(result.answer)

    if result.found and result.sources:

        st.markdown("**📚 Sources**")

        for src in result.sources:

            with st.expander(src.label):

                st.write(src.excerpt)

    else:

        st.caption(
            "No supporting sources: "
            "the documents do not contain this information."
        )

    st.divider()
#