
import os
import hashlib
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from openai import OpenAI

# 1. Load Groq API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

# 2. Connect to Groq
client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

# 3. Initialize ChromaDB
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="pdf_documents"
)

# 4. Extract text from PDFs
def load_pdfs(folder="pdf_documents"):

    documents = []
    metadatas = []
    ids = []

    pdf_files = list(Path(folder).glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF files found in pdf_documents folder")

    for pdf_file in pdf_files:

        print(f"Reading: {pdf_file.name}")

        reader = PdfReader(str(pdf_file))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if not text.strip():
                continue

            # 5. Split text into chunks
            chunk_size = 500
            overlap = 100

            start = 0

            while start < len(text):

                chunk = text[start:start + chunk_size]

                if chunk.strip():

                    chunk_id = hashlib.sha256(
                        f"{pdf_file.name}_{page_number}_{start}".encode()
                    ).hexdigest()

                    documents.append(chunk)

                    metadatas.append({
                        "source": pdf_file.name,
                        "page": page_number
                    })

                    ids.append(chunk_id)

                start += chunk_size - overlap

    if not documents:
        raise ValueError(
            "No extractable text found. PDF may be scanned."
        )

    return documents, metadatas, ids


# 6. Store chunks in ChromaDB
def process_documents():

    documents, metadatas, ids = load_pdfs()

    collection.upsert(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Successfully stored {len(documents)} chunks!")
    print("PDF processing completed!")


# 7. Retrieve relevant information
def retrieve(question):

    results = collection.query(
        query_texts=[question],
        n_results=min(3, collection.count())
    )

    if not results["documents"] or not results["documents"][0]:
        return []

    retrieved = []

    for doc, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        retrieved.append({
            "text": doc,
            "source": metadata["source"],
            "page": metadata["page"]
        })

    return retrieved


# 8. Generate answer using Groq
def ask_rag(question):

    retrieved_chunks = retrieve(question)

    if not retrieved_chunks:
        return "I don't know based on the uploaded documents."

    context = "\n\n".join([
        f"Source: {item['source']}, "
        f"Page: {item['page']}\n{item['text']}"
        for item in retrieved_chunks
    ])

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only using the supplied document context. "
                    "If information is unavailable, say you don't know. "
                    "Mention the source document and page number."
                )
            },
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {question}
                """
            }
        ]
    )

    return response.choices[0].message.content


# 9. Main application
if __name__ == "__main__":

    print("\nWelcome to PDF RAG Agent!")

    try:
        process_documents()

        while True:

            question = input(
                "\nAsk a question (type exit to stop): "
            )

            if question.lower() == "exit":
                print("Goodbye!")
                break

            if not question.strip():
                print("Please enter a question.")
                continue

            try:
                answer = ask_rag(question)
                print("\nRAG Answer:", answer)

            except Exception as error:
                print("Question answering error:", error)

    except Exception as error:
        print("Document processing error:", error)
        sys.exit(1)
