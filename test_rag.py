
from rag import ask_question


# ==========================================
# 1. Terminal-based RAG Testing
# ==========================================

def main():

    print("=" * 60)
    print("          DOCUMENT QUESTION ANSWERING SYSTEM")
    print("=" * 60)

    print("\nRAG system initialized successfully!")

    while True:

        question = input(
            "\nEnter your question (or type 'exit' to quit): "
        )

        if question.lower().strip() == "exit":
            print("\nExiting application...")
            break

        if not question.strip():
            print("Please enter a valid question.")
            continue

        try:

            # Generate answer using RAG pipeline
            result = ask_question(question)

            # Display generated answer
            print("\n" + "=" * 60)
            print("ANSWER")
            print("=" * 60)

            print(result["answer"])

            # Display source documents
            print("\n" + "=" * 60)
            print("SOURCE DOCUMENTS")
            print("=" * 60)

            source_documents = result["source_documents"]

            if not source_documents:
                print("No source documents were retrieved.")

            for i, doc in enumerate(source_documents, start=1):

                print(f"\nSource Document {i}")

                print(
                    "File:",
                    doc.metadata.get("source", "Unknown")
                )

                page = doc.metadata.get("page", "Unknown")

                if isinstance(page, int):
                    page = page + 1

                print("Page:", page)

                print("\nRetrieved Content:")
                print(doc.page_content)

                print("-" * 60)

        except Exception as e:

            print(f"\nAn error occurred: {e}")


# ==========================================
# 2. Application Entry Point
# ==========================================

if __name__ == "__main__":
    main()
