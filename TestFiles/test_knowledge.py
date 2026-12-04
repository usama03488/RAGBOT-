
from tools import knowledge_search


questions = [
    "What is feature engineering?",
    "Why is feature engineering important?",
    "What is the capital of Japan?"
]

for question in questions:

    print("\n" + "=" * 60)
    print(f"QUESTION: {question}")
    print("=" * 60)

    result = knowledge_search.invoke({
        "query": question
    })

    print("\nRETRIEVED INFORMATION:")
    print(result)

    print("=" * 60)
