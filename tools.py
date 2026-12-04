
import ast
import math
import operator

from langchain_core.tools import tool


# Supported mathematical operations
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_evaluate(node):
    """
    Safely evaluate a mathematical expression
    using Python's Abstract Syntax Tree (AST).
    """

    # Numbers
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ValueError("Only numeric values are allowed.")

        return node.value

    # Binary operations: +, -, *, /, etc.
    elif isinstance(node, ast.BinOp):

        operator_type = type(node.op)

        if operator_type not in OPERATORS:
            raise ValueError("Unsupported mathematical operator.")

        left = safe_evaluate(node.left)
        right = safe_evaluate(node.right)

        # Prevent excessively large exponent calculations
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large.")

        result = OPERATORS[operator_type](left, right)

        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("Result is too large or invalid.")

        if isinstance(result, int) and result.bit_length() > 1024:
            raise ValueError("Result is too large.")

        return result

    # Unary operations: -5, +5
    elif isinstance(node, ast.UnaryOp):

        operator_type = type(node.op)

        if operator_type not in OPERATORS:
            raise ValueError("Unsupported unary operator.")

        value = safe_evaluate(node.operand)

        return OPERATORS[operator_type](value)

    else:
        raise ValueError("Invalid mathematical expression.")


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.

    Use this tool when the user asks for calculations involving
    addition, subtraction, multiplication, division, powers,
    modulo, or parentheses.

    Examples:
    - 10 + 20
    - 50 * 4
    - (100 + 50) / 3
    - 2 ** 5
    """

    try:
        if not expression or len(expression) > 200:
            return "Error: Expression is empty or too long."

        # Parse the expression into an AST
        parsed_expression = ast.parse(expression, mode="eval")

        # Limit expression complexity
        if sum(1 for _ in ast.walk(parsed_expression)) > 100:
            return "Error: Expression is too complex."

        # Safely evaluate the AST
        result = safe_evaluate(parsed_expression.body)

        return f"Result: {result}"

    except ZeroDivisionError:
        return "Error: Division by zero is not allowed."

    except (ValueError, TypeError, OverflowError):
        return "Error: Invalid or unsupported mathematical expression."

    except SyntaxError:
        return "Error: Invalid mathematical syntax."
