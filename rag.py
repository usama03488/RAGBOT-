
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==========================================
# 1. Configuration
# ==========================================

load_dotenv()

VECTORSTORE_PATH = "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODEL = "openai/gpt-oss-20b"

TOP_K = 3


# ==========================================
# 2. Initialize Embeddings
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# ==========================================
# 3. Load FAISS Database
# ==========================================

if not Path(VECTORSTORE_PATH).exists():
    raise FileNotFoundError(
        f"FAISS database not found: {VECTORSTORE_PATH}"
    )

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
# 5. Initialize GPT-OSS through Groq
# ==========================================

if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY is missing. Check your .env file."
    )

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0
)


# ==========================================
# 6. Create Question Rewriting Prompt
# ==========================================

contextualize_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a question reformulation assistant.

        Your task is to understand the latest user question
        using the previous conversation history.

        Instructions:

        1. If the question is a follow-up, rewrite it as a
           standalone question.
        2. Resolve references such as "it", "they", "this",
           and "that" using conversation history.
        3. Preserve the original meaning of the question.
        4. Do not answer the question.
        5. If the question is already standalone, return it
           without unnecessary changes.
        6. Do not add information that was not provided.

        Return only the reformulated question.
        """
    ),
    (
        "human",
        """
        Conversation History:
        {chat_history}

        Latest User Question:
        {question}
        """
    )
])


# ==========================================
# 7. Create Final RAG Prompt
# ==========================================

rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are RAGBot, an AI assistant that answers
        questions using the supplied document.

        Follow these instructions:

        1. Use the retrieved document context as your
           primary and only factual knowledge source.
        2. Do not use external knowledge.
        3. Use conversation history to understand the
           user's intent and follow-up questions.
        4. Never treat previous assistant responses as
           verified document facts.
        5. Do not invent information.
        6. If the answer cannot be found in the retrieved
           context, respond:

           "I could not find the answer to this question
           in the provided document."

        7. Provide clear and understandable answers.
        8. Keep the answer relevant to the latest question.

        Conversation History:
        {chat_history}

        Retrieved Document Context:
        {context}
        """
    ),
    (
        "human",
        "User Question: {question}"
    )
])


# ==========================================
# 8. Initialize Output Parser
# ==========================================

output_parser = StrOutputParser()


# ==========================================
# 9. Create Conversational RAG Function
# ==========================================

def ask_question(question, chat_history=None):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if chat_history is None:
        chat_history = []

    # Format previous conversation
    history_text = ""

    for message in chat_history:

        role = message.get("role", "user")

        if role not in ["user", "assistant"]:
            continue

        content = message.get("content", "")

        if content:
            history_text += (
                f"{role.capitalize()}: {content}\n"
            )

    # ======================================
    # A. Understand Follow-up Question
    # ======================================

    standalone_question = (
        contextualize_prompt
        | llm
        | output_parser
    ).invoke({
        "chat_history": history_text or "No previous conversation.",
        "question": question
    })

    standalone_question = standalone_question.strip()

    # ======================================
    # B. Retrieve Relevant Documents
    # ======================================

    retrieved_docs = retriever.invoke(standalone_question)

    if not retrieved_docs:

        return {
            "answer": (
                "I could not find the answer to this question "
                "in the provided document."
            ),
            "source_documents": []
        }

    # ======================================
    # C. Prepare Retrieved Context
    # ======================================

    context = "\n\n".join(
        [
            f"Source: {doc.metadata.get('source', 'Unknown')}\n"
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"Content:\n{doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    # ======================================
    # D. Generate Answer
    # ======================================

    response = (
        rag_prompt
        | llm
        | output_parser
    ).invoke({
        "chat_history": history_text or "No previous conversation.",
        "context": context,
        "question": question
    })

    # ======================================
    # E. Return Answer and Sources
    # ======================================

    return {
        "answer": response,
        "source_documents": retrieved_docs
    }


# ==========================================
# 10. Terminal Testing
# ==========================================

if __name__ == "__main__":

    conversation_history = []

    print("\nConversational RAG System Ready!")

    while True:

        question = input("\nYou: ")

        if question.lower().strip() == "exit":
            break

        try:

            result = ask_question(
                question,
                conversation_history
            )

            answer = result["answer"]

            print("\nRAGBot:", answer)

            # Save conversation for next question
            conversation_history.append({
                "role": "user",
                "content": question
            })

            conversation_history.append({
                "role": "assistant",
                "content": answer
            })

            print("\nSource Documents:")

            for doc in result["source_documents"]:

                print(
                    "Source:",
                    doc.metadata.get("source", "Unknown")
                )

                page = doc.metadata.get("page", "Unknown")

                if isinstance(page, int):
                    page += 1

                print("Page:", page)

        except Exception as e:

            print("Error:", e)
