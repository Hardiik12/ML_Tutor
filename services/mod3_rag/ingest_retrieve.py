import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE = BASE_DIR / "knowledge_base"

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION_NAME = "ml_tutor_knowledge"

client = chromadb.HttpClient(
    host=CHROMA_HOST,
    port=CHROMA_PORT
)

embedding_function = embedding_functions.DefaultEmbeddingFunction()


def split_into_chunks(text):
    sections = text.split("\n## ")
    chunks = []

    for section in sections:
        section = section.strip()
        if not section:
            continue

        words = section.split()
        chunk_size = 120

        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)

    return chunks


def get_collection():
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"description": "ML Tutor knowledge base"}
    )


def ingest_documents():
    collection = get_collection()

    documents = []
    metadatas = []
    ids = []

    for file_path in KNOWLEDGE_BASE.glob("*.md"):
        text = file_path.read_text(encoding="utf-8")
        chunks = split_into_chunks(text)

        for index, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "source": file_path.name,
                "chunk_index": index
            })
            ids.append(f"{file_path.stem}-{index}")

    if not documents:
        raise ValueError("No knowledge-base documents found.")

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    return {"indexed_chunks": len(documents)}


def retrieve(question, top_k=5):
    collection = get_collection()

    if collection.count() == 0:
        raise ValueError("Knowledge base is empty. Ingest documents first.")

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count())
    )

    retrieved = []

    for i, document in enumerate(results["documents"][0]):
        retrieved.append({
            "content": document,
            "source": results["metadatas"][0][i]["source"],
            "chunk_index": results["metadatas"][0][i]["chunk_index"]
        })

    return retrieved


if __name__ == "__main__":
    print("Ingesting ML knowledge base...")
    print(ingest_documents())

    print("\nTesting retrieval...")
    question = "What is supervised learning?"
    chunks = retrieve(question)

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print("Source:", chunk["source"])
        print("Content:", chunk["content"])
