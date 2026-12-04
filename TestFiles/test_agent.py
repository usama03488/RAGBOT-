
from agent import ask_agent


def test_question(question):

    print("\n" + "=" * 60)
    print(f"USER QUESTION: {question}")
    print("=" * 60)

    # Get the model response
    response = ask_agent(question)

    # Display normal response content
    print("\nMODEL RESPONSE:")
    print(response.content)

    # Inspect generated tool calls
    print("\nGENERATED TOOL CALLS:")

    if response.tool_calls:

        for tool_call in response.tool_calls:

            print(f"Tool Name: {tool_call['name']}")
            print(f"Arguments: {tool_call['args']}")
            print(f"Tool Call ID: {tool_call['id']}")

    else:
        print("No tool calls generated.")

    print("=" * 60)


if __name__ == "__main__":

    while True:

        question = input("\nEnter your question (or type 'exit'): ")

        if question.lower() == "exit":
            break

        test_question(question)
