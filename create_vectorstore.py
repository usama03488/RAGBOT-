

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# 1. Configuration
# ==========================================

PDF_PATH = "data/feature_engineering.pdf"
VECTORSTORE_PATH = "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# ==========================================
# 2. Validate PDF
# ==========================================

if not Path(PDF_PATH).is_file():
    raise FileNotFoundError(
        f"PDF not found: {PDF_PATH}. "
        "Place your PDF in the project folder."
    )

print("Starting vector database creation...")


# ==========================================
# 3. Load PDF
# ==========================================

print("\nLoading PDF...")

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

if not documents:
    raise ValueError("No pages were loaded from the PDF.")

print(f"PDF loaded successfully!")
print(f"Total pages: {len(documents)}")


# ==========================================
# 4. Split PDF into chunks
# ==========================================

print("\nSplitting PDF into chunks...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    add_start_index=True
)

chunks = text_splitter.split_documents(documents)

if not chunks:
    raise ValueError("No text chunks generated from the PDF.")

print(f"Total chunks generated: {len(chunks)}")


# ==========================================
# 5. Initialize embedding model
# ==========================================

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

print("Embedding model loaded successfully!")


# ==========================================
# 6. Generate embeddings and create FAISS
# ==========================================

print("\nGenerating embeddings and creating FAISS database...")

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

print("FAISS vector database created successfully!")


# ==========================================
# 7. Save FAISS database locally
# ==========================================

print("\nSaving vector database...")

vectorstore.save_local(VECTORSTORE_PATH)

print(f"Vector database saved in: {VECTORSTORE_PATH}")


# ==========================================
# 8. Verify saved files
# ==========================================

index_file = Path(VECTORSTORE_PATH) / "index.faiss"
metadata_file = Path(VECTORSTORE_PATH) / "index.pkl"

if index_file.exists() and metadata_file.exists():
    print("\nVector database verification successful!")
    print(f"FAISS index: {index_file}")
    print(f"Metadata file: {metadata_file}")
else:
    raise RuntimeError("FAISS database files were not created.")


# ==========================================
# 9. Final summary
# ==========================================

print("\n========== VECTOR DATABASE SUMMARY ==========")

print(f"PDF Pages: {len(documents)}")
print(f"Total Chunks: {len(chunks)}")
print(f"Embedding Model: {EMBEDDING_MODEL}")
print(f"Chunk Size: {CHUNK_SIZE}")
print(f"Chunk Overlap: {CHUNK_OVERLAP}")
print(f"Vector Database: {VECTORSTORE_PATH}")

print("\nYour RAG knowledge base is ready!")
