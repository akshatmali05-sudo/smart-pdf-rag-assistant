
import streamlit as st

from rag import (
    extract_pdf_text,
    create_chunks,
    retrieve_chunks,
    generate_answer
)


st.set_page_config(
    page_title="Smart PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)


st.title("Smart PDF RAG Assistant")

st.write(
    "Upload a PDF and ask questions based on its content."
)


uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file is not None:

    with st.spinner("Reading your document..."):
        pages = extract_pdf_text(uploaded_file)

        chunks = create_chunks(pages)

    if not chunks:
        st.error(
            "No readable text was found. "
            "This may be a scanned PDF."
        )

    else:
        st.success(
            f"Document processed: {len(pages)} pages, "
            f"{len(chunks)} chunks"
        )

        question = st.text_input(
            "Ask a question about your document"
        )

        if st.button("Generate Answer"):

            if not question.strip():
                st.warning("Please enter a question.")

            else:
                with st.spinner("Searching and generating..."):

                    try:
                        retrieved = retrieve_chunks(
                            chunks,
                            question,
                            top_k=3
                        )

                        answer = generate_answer(
                            question,
                            retrieved
                        )

                        st.subheader("Answer")
                        st.write(answer)

                        st.subheader("Retrieved Sources")

                        for source in retrieved:
                            with st.expander(
                                f"Page {source['page']} "
                                f"| Similarity: "
                                f"{source['score']:.3f}"
                            ):
                                st.write(source["text"])

                    except Exception as error:
                        st.error(
                            f"Something went wrong: {error}"
                        )
