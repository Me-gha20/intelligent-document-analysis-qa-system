
import streamlit as st
import os
import tempfile

from pdf_processor import extract_all_pdfs
from text_chunker import split_text
from embedding_generator import generate_embeddings
from vector_store import create_vector_store
from retriever import retrieve_documents
from llm_generator import generate_answer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RFP Analysis System",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# 2. APPLICATION TITLE
# ==========================================

st.title("📄 RFP Analysis System")

st.caption(
    "AI-powered document analysis using "
    "Retrieval Augmented Generation (RAG) and LLM"
)

st.divider()


# ==========================================
# 3. SIDEBAR - PDF UPLOAD
# ==========================================

with st.sidebar:

    st.header("📁 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        use_container_width=True
    )

    if process_button:

        if not uploaded_files:

            st.warning("Please upload PDF documents first.")

        else:

            with st.spinner("Processing PDF documents..."):

                with tempfile.TemporaryDirectory() as temp_folder:

                    # Save uploaded PDFs
                    for uploaded_file in uploaded_files:

                        file_path = os.path.join(
                            temp_folder,
                            uploaded_file.name
                        )

                        with open(file_path, "wb") as file:

                            file.write(
                                uploaded_file.getbuffer()
                            )

                    # Extract PDF text
                    documents = extract_all_pdfs(temp_folder)

                    if not documents:

                        st.error(
                            "No readable PDF documents found."
                        )

                    else:

                        # Create chunks
                        chunks = []
                        chunk_sources = []

                        for document in documents:

                            document_chunks = split_text(
                                document["text"]
                            )

                            chunks.extend(document_chunks)

                            chunk_sources.extend(
                                [document["filename"]]
                                * len(document_chunks)
                            )

                        if not chunks:

                            st.error(
                                "No text chunks were generated."
                            )

                        else:

                            # Generate embeddings
                            embeddings = generate_embeddings(
                                chunks
                            )

                            # Create FAISS database
                            index = create_vector_store(
                                embeddings
                            )

                            # Store data in Streamlit session
                            st.session_state["chunks"] = chunks

                            st.session_state["chunk_sources"] = (
                                chunk_sources
                            )

                            st.session_state["index"] = index

                            st.session_state["processed_files"] = [
                                document["filename"]
                                for document in documents
                            ]

                            # Reset chat for new documents
                            st.session_state["messages"] = []

                            st.success(
                                "Documents processed successfully!"
                            )


    # ======================================
    # 4. DISPLAY PROCESSED DOCUMENTS
    # ======================================

    if "processed_files" in st.session_state:

        st.divider()

        st.subheader("Processed Documents")

        for filename in st.session_state["processed_files"]:

            st.write(f"📄 {filename}")

        st.success(
            f"{len(st.session_state['processed_files'])} "
            "document(s) ready"
        )


# ==========================================
# 5. MAIN CHAT INTERFACE
# ==========================================

st.subheader("💬 Ask Questions About Your Documents")


# Check whether documents are processed
if "index" not in st.session_state:

    st.info(
        "Please upload and process PDF documents "
        "using the sidebar to start."
    )

else:

    # Initialize chat history
    if "messages" not in st.session_state:

        st.session_state["messages"] = []


    # ======================================
    # 6. DISPLAY CHAT HISTORY
    # ======================================

    for message in st.session_state["messages"]:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            # Display sources and similarity scores
            if message["role"] == "assistant":

                sources = message.get("sources", [])
                scores = message.get("scores", [])

                if sources or scores:

                    with st.expander(
                        "📚 View Source Documents and Scores"
                    ):

                        st.markdown("**Source PDF Files**")

                        if sources:

                            for source in sources:

                                st.write(f"📄 {source}")

                        else:

                            st.write("No source documents found.")

                        st.divider()

                        st.markdown(
                            "**Retrieval Similarity Scores**"
                        )

                        if scores:

                            for i, score in enumerate(scores):

                                st.progress(
                                    max(
                                        0.0,
                                        min(float(score), 1.0)
                                    )
                                )

                                st.caption(
                                    f"Retrieved chunk {i + 1}: "
                                    f"{score:.4f}"
                                )

                        else:

                            st.write("No similarity scores available.")


    # ======================================
    # 7. CHAT INPUT
    # ======================================

    question = st.chat_input(
        "Ask something about your uploaded documents..."
    )


    if question:

        # Display user question
        st.session_state["messages"].append({

            "role": "user",
            "content": question

        })

        with st.chat_message("user"):

            st.write(question)


        # ==================================
        # 8. RETRIEVE RELEVANT DOCUMENTS
        # ==================================

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                results = retrieve_documents(
                    question,
                    st.session_state["chunks"],
                    st.session_state["index"],
                    st.session_state["chunk_sources"]
                )


                # ==================================
                # 9. GENERATE ANSWER
                # ==================================

                if not results:

                    answer = (
                        "No relevant information found "
                        "in the uploaded documents."
                    )

                    sources = []
                    scores = []

                else:

                    # Combine retrieved text
                    context = "\n".join(
                        result["text"]
                        for result in results
                    )

                    # Generate LLM answer
                    answer = generate_answer(
                        question,
                        context
                    )

                    # Identify source PDFs
                    sources = list(
                        dict.fromkeys(
                            result["source"]
                            for result in results
                        )
                    )

                    # Get similarity scores
                    scores = [
                        result["score"]
                        for result in results
                    ]


                # ==================================
                # 10. DISPLAY AI ANSWER
                # ==================================

                st.markdown("### AI Answer")

                st.write(answer)


                # ==================================
                # 11. DISPLAY SOURCES AND SCORES
                # ==================================

                if sources or scores:

                    with st.expander(
                        "📚 View Source Documents and Scores"
                    ):

                        st.markdown("**Source PDF Files**")

                        for source in sources:

                            st.write(f"📄 {source}")

                        st.divider()

                        st.markdown(
                            "**Retrieval Similarity Scores**"
                        )

                        for i, score in enumerate(scores):

                            st.progress(
                                max(
                                    0.0,
                                    min(float(score), 1.0)
                                )
                            )

                            st.caption(
                                f"Retrieved chunk {i + 1}: "
                                f"{score:.4f}"
                            )


                # ==================================
                # 12. SAVE ASSISTANT RESPONSE
                # ==================================

                st.session_state["messages"].append({

                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "scores": scores

                })


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "Built using Python | Streamlit | "
    "FAISS | Sentence Transformers | Ollama"
)
