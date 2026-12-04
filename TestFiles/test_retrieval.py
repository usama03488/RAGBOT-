
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ==========================================
# 1. Configuration
# ==========================================

VECTORSTORE_PATH = "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Number of relevant chunks to retrieve
TOP_K = 3


# ==========================================
# 2. Initialize Embedding Model
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# ==========================================
# 3. Load Saved FAISS Database
# ==========================================

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS database loaded successfully!")


# ==========================================
# 4. Configure Retriever
# ==========================================

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": TOP_K}
)


# ==========================================
# 5. Accept User Question
# ==========================================

while True:

    question = input("\nEnter your question (or type 'exit' to quit): ")

    if question.lower() == "exit":
        print("Exiting...")
        break

    if not question.strip():
        print("Please enter a valid question.")
        continue

    # ==========================================
    # 6. Retrieve Relevant Documents
    # ==========================================

    retrieved_docs = retriever.invoke(question)

    print("\n" + "=" * 60)
    print(f"QUESTION: {question}")
    print("=" * 60)

    # ==========================================
    # 7. Display Retrieved Content
    # ==========================================

    if not retrieved_docs:
        print("No relevant documents found.")
        continue

    for i, doc in enumerate(retrieved_docs, start=1):

        print(f"\n--- Retrieved Chunk {i} ---")

        print("\nContent:")
        print(doc.page_content)

        print("\nSource Information:")
        print(doc.metadata)

        print("-" * 60)
