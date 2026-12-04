
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================
# 1. Load PDF
# ==========================================

pdf_path = "data/feature_engineering.pdf"

print("Loading PDF...")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"PDF loaded successfully!")
print(f"Total PDF pages: {len(documents)}")


# ==========================================
# 2. Experiment with chunk sizes
# ==========================================

experiments = [
    {"chunk_size": 500, "chunk_overlap": 100},
    {"chunk_size": 1000, "chunk_overlap": 200},
    {"chunk_size": 1500, "chunk_overlap": 300}
]

print("\n========== CHUNKING EXPERIMENTS ==========")

for experiment in experiments:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=experiment["chunk_size"],
        chunk_overlap=experiment["chunk_overlap"]
    )

    chunks = splitter.split_documents(documents)

    print(f"\nChunk Size: {experiment['chunk_size']}")
    print(f"Chunk Overlap: {experiment['chunk_overlap']}")
    print(f"Total Chunks: {len(chunks)}")


# ==========================================
# 3. Apply selected chunking configuration
# ==========================================

chunk_size = 1000
chunk_overlap = 200

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    add_start_index=True
)

chunks = text_splitter.split_documents(documents)


# ==========================================
# 4. Display total chunks
# ==========================================

print("\n========== FINAL CHUNKING RESULTS ==========")

print(f"Total PDF Pages: {len(documents)}")
print(f"Chunk Size: {chunk_size}")
print(f"Chunk Overlap: {chunk_overlap}")
print(f"Total Generated Chunks: {len(chunks)}")


# ==========================================
# 5. Inspect sample chunks
# ==========================================

print("\n========== SAMPLE CHUNKS ==========")

for index, chunk in enumerate(chunks[:3]):

    print(f"\n--- CHUNK {index + 1} ---")

    print("\nText:")
    print(chunk.page_content[:500])

    print("\nMetadata:")
    print(chunk.metadata)

    print(f"\nChunk Characters: {len(chunk.page_content)}")


# ==========================================
# 6. Verify chunking
# ==========================================

if chunks:
    print("\nChunking completed successfully!")

    print(f"Original Pages: {len(documents)}")
    print(f"Generated Chunks: {len(chunks)}")

    print("\nDocument chunking is ready for embeddings.")

else:
    print("\nNo chunks generated. Check your PDF content.")
