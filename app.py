
import streamlit as st
from rag import ask_question


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="RAGBot",
    page_icon="🤖",
    layout="centered"
)


# ==========================================
# 2. Application Header
# ==========================================

st.title("🤖 RAGBot")

st.write(
    "Your conversational AI assistant. "
    "Ask questions about your PDF and continue "
    "the conversation with follow-up questions."
)

st.divider()


# ==========================================
# 3. Initialize Conversation History
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 4. Display Previous Messages
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display source documents
        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View Source Documents"):

                    for i, doc in enumerate(sources, start=1):

                        st.markdown(f"**Source Document {i}**")

                        st.write(
                            "File:",
                            doc.metadata.get("source", "Unknown")
                        )

                        page = doc.metadata.get("page", "Unknown")

                        if isinstance(page, int):
                            page += 1

                        st.write("Page:", page)

                        st.write("Retrieved Content:")

                        st.write(doc.page_content)

                        st.divider()


# ==========================================
# 5. Chat Input
# ==========================================

question = st.chat_input(
    "Ask something about your document..."
)


# ==========================================
# 6. Process User Question
# ==========================================

if question:

    # Create conversation history BEFORE adding
    # the current question.

    chat_history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.messages
    ]

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            "Understanding conversation and searching documents..."
        ):

            try:

                # Pass current question and previous history
                result = ask_question(
                    question=question,
                    chat_history=chat_history
                )

                answer = result["answer"]

                sources = result["source_documents"]

                # Display answer
                st.markdown(answer)

                # Display retrieved sources
                if sources:

                    with st.expander("📚 View Source Documents"):

                        for i, doc in enumerate(sources, start=1):

                            st.markdown(
                                f"**Source Document {i}**"
                            )

                            st.write(
                                "File:",
                                doc.metadata.get("source", "Unknown")
                            )

                            page = doc.metadata.get("page", "Unknown")

                            if isinstance(page, int):
                                page += 1

                            st.write("Page:", page)

                            st.write("Retrieved Content:")

                            st.write(doc.page_content)

                            st.divider()

                # Store assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                error_message = f"Something went wrong: {e}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })


# ==========================================
# 7. Clear Conversation
# ==========================================

if st.session_state.messages:

    if st.button("Clear Conversation"):

        st.session_state.messages = []

        st.rerun()
