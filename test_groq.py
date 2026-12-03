
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# 1. Load environment variables
load_dotenv()

# 2. Get Groq API key
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# 3. Initialize Groq chat model
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=groq_api_key
)

# 4. Send a test question
question = "What is Retrieval-Augmented Generation (RAG)? Explain in two sentences."

print("Connecting to Groq API...")
print(f"\nQuestion: {question}")

# 5. Get model response
response = llm.invoke(question)

# 6. Display response
print("\nGroq Response:")
print(response.content)

print("\nGroq API connection successful!")
