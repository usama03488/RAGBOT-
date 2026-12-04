
import ast
import operator
from functools import lru_cache

from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ==========================================
# 1. Configuration
# ==========================================

VECTORSTORE_PATH = "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 4


# ==========================================
# 2. Calculator Tool
# ==========================================

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def safe_calculate(node):

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    elif isinstance(node, ast.BinOp):

        op = type(node.op)

        if op not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported mathematical operator.")

        left = safe_calculate(node.left)
        right = safe_calculate(node.right)

        return ALLOWED_OPERATORS[op](left, right)

    elif isinstance(node, ast.UnaryOp):

        op = type(node.op)

        if op not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported unary operator.")

        return ALLOWED_OPERATORS[op](safe_calculate(node.operand))

    else:
        raise ValueError("Invalid mathematical expression.")


@tool
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.

    Use this tool for addition, subtraction, multiplication,
    division, percentages, and other arithmetic calculations.

    Args:
        expression: Mathematical expression to calculate.
    """

    try:
        parsed_expression = ast.parse(expression, mode="eval")

        result = safe_calculate(parsed_expression.body)

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"


# ==========================================
# 3. Load Existing FAISS Database
# ==========================================

@lru_cache(maxsize=1)
def load_vectorstore():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


# ==========================================
# 4. Knowledge Search Tool
# ==========================================

@tool
def knowledge_search(query: str) -> str:
    """
    Search the existing FAISS knowledge base for relevant information.

    Use this tool when the user asks questions about information
    stored in uploaded PDFs, documents, or the knowledge base.

    Accepts a natural-language query and retrieves the most
    relevant document chunks.

    Args:
        query: Natural-language question to search in the knowledge base.
    """

    try:

        # Load existing FAISS database
        vectorstore = load_vectorstore()

        # Retrieve relevant document chunks
        results = vectorstore.similarity_search_with_score(
            query,
            k=TOP_K
        )

        if not results:
            return "No relevant information found in the knowledge base."

        retrieved_chunks = []

        for doc, score in results:

            content = doc.page_content

            source = doc.metadata.get("source", "Unknown source")

            page = doc.metadata.get("page", "Unknown page")

            retrieved_chunks.append(
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {content}"
            )

        return "\n\n---\n\n".join(retrieved_chunks)

    except Exception as e:

        return f"Knowledge search error: {str(e)}"


# ==========================================
# 5. Available Tools
# ==========================================

tools = [
    calculator,
    knowledge_search
]
