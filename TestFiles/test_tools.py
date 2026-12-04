
from tools import calculator


test_expressions = [
    "10 + 20",
    "50 * 4",
    "(100 + 50) / 3",
    "2 ** 5",
    "10 / 0",
    "import os",
    "__import__('os').system('dir')"
]

for expression in test_expressions:

    result = calculator.invoke({
        "expression": expression
    })

    print(f"Expression: {expression}")
    print(f"Output: {result}")
    print("-" * 40)
