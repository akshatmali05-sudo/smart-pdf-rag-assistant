
import os

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


load_dotenv()


def extract_pdf_text(pdf_file):
    """Extract text from each PDF page."""
    reader = PdfReader(pdf_file)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def create_chunks(pages, chunk_size=800, overlap=150):
    """Split page text into overlapping chunks."""
    chunks = []

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "page": page["page"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


def retrieve_chunks(chunks, question, top_k=3):
    """Retrieve chunks using TF-IDF and cosine similarity."""
    documents = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer()

    document_vectors = vectorizer.fit_transform(documents)
    question_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        question_vector,
        document_vectors
    ).flatten()

    best_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in best_indices:
        score = float(similarities[index])

        if score > 0:
            results.append({
                "page": chunks[index]["page"],
                "text": chunks[index]["text"],
                "score": score
            })

    return results


def generate_answer(question, retrieved_chunks):
    """Generate an answer using the retrieved document context."""
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    if not retrieved_chunks:
        return (
            "I could not find sufficiently relevant information "
            "in the uploaded document."
        )

    client = Groq(api_key=api_key)

    context = "\n\n".join(
        f"Page {chunk['page']}:\n{chunk['text']}"
        for chunk in retrieved_chunks
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document question-answering assistant. "
                    "Answer using only the provided document context. "
                    "If the answer is not present, say that the "
                    "document does not provide sufficient information. "
                    "Do not invent facts."
                )
            },
            {
                "role": "user",
                "content": (
                    f"DOCUMENT CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ],
        max_completion_tokens=1000
    )

    return response.choices[0].message.content
