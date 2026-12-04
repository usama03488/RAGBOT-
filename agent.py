
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from tools import calculator, knowledge_search


# ==========================================
# 1. Load Environment Variables
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# ==========================================
# 2. Initialize GPT-OSS using Groq
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=api_key
)


# ==========================================
# 3. Register Available Tools
# ==========================================

tools = [
    calculator,
    knowledge_search
]

# Create a dictionary to identify tools by name
tool_map = {
    tool.name: tool
    for tool in tools
}


# ==========================================
# 4. Bind Tools to GPT-OSS
# ==========================================

llm_with_tools = llm.bind_tools(tools)


# ==========================================
# 5. System Instructions
# ==========================================

system_message = SystemMessage(
    content=(
        "You are a helpful AI assistant with access to two tools.\n\n"

        "1. CALCULATOR:\n"
        "Use the calculator tool for mathematical calculations, "
        "including addition, subtraction, multiplication, "
        "division, percentages, and numerical expressions.\n\n"

        "2. KNOWLEDGE SEARCH:\n"
        "Use the knowledge_search tool for questions about "
        "information stored in the existing FAISS knowledge base, "
        "PDFs, and documents.\n\n"

        "TOOL SELECTION RULES:\n"
        "- Mathematical questions: use calculator.\n"
        "- Questions about stored documents: use knowledge_search.\n"
        "- Questions requiring both: use both tools when necessary.\n"
        "- General questions: respond normally without unnecessary tools.\n"
        "- Never invent information from the knowledge base.\n"
        "- After receiving tool results, provide a clear final answer."
    )
)


# ==========================================
# 6. Agent Function with Tool Execution
# ==========================================

def ask_agent(question: str):
    """
    Complete agent workflow:

    1. Receive user question.
    2. Send question to GPT-OSS.
    3. Inspect response for tool calls.
    4. Identify requested tools.
    5. Extract tool arguments.
    6. Execute requested tools.
    7. Collect tool results.
    8. Associate results using tool_call_id.
    9. Send results back to GPT-OSS.
    10. Return the final response.

    Supports multiple tool calls and tool errors.
    """

    messages = [
        system_message,
        HumanMessage(content=question)
    ]

    # Maximum number of tool-calling rounds
    MAX_ITERATIONS = 5

    for iteration in range(MAX_ITERATIONS):

        # ----------------------------------
        # Ask GPT-OSS
        # ----------------------------------

        response = llm_with_tools.invoke(messages)

        # Add model response to conversation history
        messages.append(response)

        # ----------------------------------
        # Check whether model requested tools
        # ----------------------------------

        if not response.tool_calls:

            # No tool requested: return normal answer
            return response

        # ----------------------------------
        # Execute requested tools
        # ----------------------------------

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            print(f"\nExecuting tool: {tool_name}")
            print(f"Arguments: {tool_args}")

            try:

                # Identify requested tool
                selected_tool = tool_map.get(tool_name)

                if selected_tool is None:
                    raise ValueError(
                        f"Tool '{tool_name}' is not registered."
                    )

                # Execute the tool with its arguments
                result = selected_tool.invoke(tool_args)

                print(f"Tool Result: {result}")

            except Exception as e:

                # Handle tool execution errors
                result = f"Tool execution failed: {str(e)}"

                print(result)

            # ----------------------------------
            # Associate result with tool call
            # ----------------------------------

            tool_message = ToolMessage(
                content=str(result),
                tool_call_id=tool_call_id
            )

            messages.append(tool_message)

        # ----------------------------------
        # Continue loop
        # GPT-OSS receives tool results and
        # generates a final answer or requests
        # another tool if necessary.
        # ----------------------------------

    raise RuntimeError(
        "Maximum tool execution iterations reached. "
        "The model did not produce a final response."
    )


# ==========================================
# 7. Run Agent
# ==========================================

if __name__ == "__main__":

    print("GPT-OSS Agent is running!")
    print("Available tools: calculator, knowledge_search")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYou: ")

        if question.lower().strip() == "exit":
            print("Agent stopped.")
            break

        if not question.strip():
            continue

        try:

            response = ask_agent(question)

            print("\nAssistant:")

            print(response.content)

        except Exception as e:

            print(f"\nError: {str(e)}")
