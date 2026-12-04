
import streamlit as st

from agent import ask_agent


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
    "Your Agentic Knowledge Assistant. "
    "Ask questions about your PDF, perform calculations, "
    "or ask general questions."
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


# ==========================================
# 5. Chat Input
# ==========================================

question = st.chat_input(
    "Ask me anything..."
)


# ==========================================
# 6. Process User Question
# ==========================================

if question:

    # --------------------------------------
    # Build conversation context
    # --------------------------------------

    chat_history = ""

    for message in st.session_state.messages:

        role = message["role"].capitalize()

        content = message["content"]

        chat_history += f"{role}: {content}\n"

    # Combine previous conversation with
    # the current question

    contextualized_question = f"""
    Previous conversation:

    {chat_history if chat_history else "No previous conversation."}

    Current user question:
    {question}

    Answer the current question using the previous
    conversation as context when relevant.
    """

    # --------------------------------------
    # Store and display user message
    # --------------------------------------

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    # --------------------------------------
    # Generate Agent Response
    # --------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Thinking... Searching knowledge base or executing tools..."
        ):

            try:

                # Communicate with the agent
                response = ask_agent(
                    contextualized_question
                )

                # Extract final assistant response
                answer = response.content

                # Handle empty response
                if not answer:
                    answer = "I couldn't generate a response. Please try again."

                # Display final response
                st.markdown(answer)

                # Store assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                error_message = f"Something went wrong: {str(e)}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })


# ==========================================
# 7. Clear Conversation
# ==========================================

if st.session_state.messages:

    if st.button("Clear Conversation"):

        st.session_state.messages = []

        st.rerun()
