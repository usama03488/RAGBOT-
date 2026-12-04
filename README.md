# 🤖 RAGBot – Agentic Knowledge Assistant

An AI-powered conversational assistant built using **Python, LangChain, Groq API, FAISS, Hugging Face Embeddings, and Streamlit**.

RAGBot uses an AI agent that can understand user questions, decide which tools to use, retrieve information from an existing PDF knowledge base, perform mathematical calculations, and generate final responses.

---

## 1. Project Overview

The purpose of this project is to build an Agentic Knowledge Assistant that can answer questions using both an existing knowledge base and external tool functionality.

Unlike a basic Retrieval-Augmented Generation (RAG) application, this project uses an AI agent that can decide when to execute available tools based on the user's question.

### Main Features

- **Conversational AI:** Accepts questions through a Streamlit chat interface.
- **Knowledge Retrieval:** Searches PDF documents stored in an existing FAISS vector database.
- **Calculator Tool:** Performs mathematical calculations using a custom Python calculator.
- **AI Agent:** Decides which tool to use based on the user's question.
- **Multiple Tool Execution:** Supports executing multiple tools when necessary.
- **Conversation History:** Maintains previous messages to support follow-up questions.
- **Final Response Generation:** Uses tool results to generate understandable answers.
- **Interactive Interface:** Provides a user-friendly chat interface with loading indicators.

---

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | Agent and tool integration |
| Groq API | Provides access to the language model |
| GPT-OSS 20B | Language model used by the agent |
| Hugging Face | Generates document embeddings |
| Sentence Transformers | Converts text into vector embeddings |
| FAISS | Stores and retrieves document embeddings |
| Streamlit | Provides the web-based chat interface |
| python-dotenv | Loads environment variables from `.env` |
| PyPDFLoader | Loads PDF documents |
| RecursiveCharacterTextSplitter | Splits documents into smaller chunks |

---

## 3. Project Architecture

The application follows an agent-based architecture.

### How the Application Works

1. The user enters a question in the Streamlit chat interface.
2. The application sends the question and previous conversation context to the AI agent.
3. The agent analyzes the question.
4. The agent decides whether to:
   - Answer directly.
   - Use the calculator tool.
   - Use the knowledge-search tool.
   - Use multiple tools when necessary.
5. The selected tool executes the requested operation.
6. The tool returns its result to the agent.
7. The agent processes the result and generates a final response.
8. Streamlit displays the final response to the user.

### Architecture Diagram

```text
                 USER
                   |
                   v
           STREAMLIT APP
               app.py
                   |
                   v
              AI AGENT
              agent.py
                   |
                   v
             GROQ LLM
          GPT-OSS 20B
                   |
                   v
          TOOL SELECTION
                   |
          +--------+--------+
          |                 |
          v                 v
     CALCULATOR        KNOWLEDGE SEARCH
       TOOL                 TOOL
          |                 |
          v                 v
     Python AST          FAISS DATABASE
     Calculation          PDF Chunks
          |                 |
          +--------+--------+
                   |
                   v
             TOOL RESULTS
                   |
                   v
              GROQ LLM
                   |
                   v
           FINAL RESPONSE
                   |
                   v
             STREAMLIT UI
                   |
                   v
                 USER
```

---

## 4. Project Structure

The project directory is organized as follows:

```text
RAGBOT/
│
├── venv/                    # Python virtual environment
│
├── faiss_index/             # Existing FAISS vector database
│   ├── index.faiss
│   └── index.pkl
│
├── .env                     # Environment variables and API key
├── .gitignore               # Files excluded from Git
│
├── app.py                   # Streamlit application
├── agent.py                 # AI agent and tool execution loop
├── tools.py                 # Calculator and knowledge-search tools
├── rag.py                   # Original RAG implementation
│
├── sample.pdf               # Example PDF document (if included)
├── README.md                # Project documentation
└── requirements.txt         # Project dependencies
```

**Note:** The actual project may contain additional scripts used to load PDFs, split documents, generate embeddings, and create the FAISS database.

The Streamlit application communicates with `agent.py` rather than directly calling `rag.py`.

---

## 5. Prerequisites

Before running the project, make sure the following are installed:

- Python
- pip (Python package manager)
- Visual Studio Code or another Python IDE
- A Groq API key
- Git (optional)

You also need an existing FAISS vector database created using the same embedding model that will be used when loading it.

---

## 6. Installation and Setup

### Step 1: Clone or Open the Project

Open your project directory in Visual Studio Code.

```bash
cd RAGBOT
```

### Step 2: Create a Virtual Environment

Create a Python virtual environment:

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
venv\Scripts\activate
```

After activation, your terminal should display:

```text
(venv)
```

### Step 4: Install Dependencies

Install the required Python packages:

```bash
pip install langchain langchain-core langchain-community langchain-groq langchain-huggingface langchain-text-splitters sentence-transformers faiss-cpu streamlit python-dotenv pypdf
```

Alternatively, if `requirements.txt` is available:

```bash
pip install -r requirements.txt
```

---

## 7. Configure Groq API

This project uses the Groq API to access the GPT-OSS 20B language model.

The language model runs through Groq's hosted API. It does not require running GPT-OSS locally using Ollama.

### Step 1: Obtain a Groq API Key

Create an API key through the Groq developer platform:

https://console.groq.com/

### Step 2: Create a `.env` File

Create a file named `.env` in the root directory of your project.

Add the following configuration:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace `your_groq_api_key_here` with your actual API key.

**Important:** Never upload your `.env` file or expose your API key publicly.

---

## 8. FAISS Knowledge Base

The project uses FAISS (Facebook AI Similarity Search) to retrieve relevant information from PDF documents.

The knowledge base contains document chunks converted into vector embeddings.

### Embedding Model

```python
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

The same embedding model must be used when creating and loading the vector database.

### Existing Vector Database

The project uses the existing FAISS database:

```text
faiss_index/
```

The knowledge-search tool loads this database and retrieves relevant document chunks.

**Important:** The application reuses the existing vector database. It does not rebuild the database every time a user asks a question.

---

## 9. Available AI Agent Tools

The agent has access to two tools:

1. Calculator
2. Knowledge Search

Both tools are defined in `tools.py`.

### 9.1 Calculator Tool

The calculator tool performs mathematical calculations.

It uses Python's Abstract Syntax Tree (AST) module to evaluate supported arithmetic expressions safely without using unrestricted `eval()`.

Supported operations include:

- Addition (+)
- Subtraction (-)
- Multiplication (*)
- Division (/)
- Floor Division (//)
- Modulus (%)
- Exponentiation (**)
- Positive and negative numbers

Example:

```text
User: What is 250 multiplied by 4?

Agent: Uses the calculator tool.

Calculator Result: 1000

Final Response: 250 multiplied by 4 equals 1000.
```

The calculator tool is implemented in `tools.py`.

### 9.2 Knowledge Search Tool

The knowledge-search tool provides access to the existing FAISS vector database.

It accepts a natural-language query and retrieves relevant document chunks.

Configuration:

```python
VECTORSTORE_PATH = "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 4
```

The `TOP_K` value determines how many relevant document chunks are retrieved.

The tool returns:

- Source document
- Page number
- Retrieved document content

Example:

```text
User: What does the uploaded PDF say about artificial intelligence?

Agent: Uses the knowledge_search tool.

Knowledge Search:
Retrieves relevant chunks from FAISS.

Final Response:
Provides an answer based on the retrieved document content.
```

If no results are returned, the tool provides a message indicating that relevant information could not be found.

---

## 10. AI Agent Implementation

The AI agent is implemented in `agent.py`.

### Language Model Configuration

The application uses `ChatGroq` to connect to the Groq API.

```python
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=api_key
)
```

### Tool Registration

Both tools are registered with the language model:

```python
tools = [calculator, knowledge_search]

tool_map = {
    tool.name: tool
    for tool in tools
}

llm_with_tools = llm.bind_tools(tools)
```

### Manual Tool Execution Loop

The agent uses a manual tool-calling loop to execute tool requests.

The process works as follows:

1. The user question is sent to the language model.
2. The model decides whether a tool is required.
3. If a tool is requested, the agent identifies its name and arguments.
4. The selected tool is executed.
5. The tool result is returned to the conversation using `ToolMessage`.
6. The language model receives the tool result.
7. The model generates a final response.

### Important LangChain Messages

The implementation uses three message types:

| Message | Purpose |
|---|---|
| SystemMessage | Defines the agent's behavior and instructions |
| HumanMessage | Contains the user's question |
| ToolMessage | Contains the result returned by an executed tool |

### Tool Call IDs

Every tool execution is associated with its corresponding `tool_call_id`.

This allows the agent to correctly connect tool requests with their results.

### Maximum Iterations

The agent uses a maximum iteration limit:

```python
MAX_ITERATIONS = 5
```

This prevents the agent from executing tools indefinitely.

After receiving tool results, the agent continues processing until it generates a final response or reaches the iteration limit.

---

## 11. Streamlit Application

The user interface is implemented in `app.py`.

The application imports the agent:

```python
from agent import ask_agent
```

It does not directly call the original RAG pipeline.

### Main Interface Features

**1. Chat Input**

Users can enter questions through Streamlit's chat input:

```python
question = st.chat_input("Ask me anything...")
```

**2. Display User Messages**

User messages are displayed using:

```python
with st.chat_message("user"):
    st.markdown(question)
```

**3. Display Assistant Responses**

The final response from the agent is displayed using:

```python
with st.chat_message("assistant"):
    st.markdown(answer)
```

**4. Loading Indicator**

A spinner is displayed while the agent processes the question:

```python
with st.spinner("Thinking... Searching knowledge base or executing tools..."):
    response = ask_agent(contextualized_question)
```

**5. Conversation History**

Streamlit's session state stores previous messages:

```python
if "messages" not in st.session_state:
    st.session_state.messages = []
```

Previous messages are passed as context to the agent so it can understand follow-up questions.

**6. Clear Conversation**

The application provides a button to clear the conversation:

```python
if st.button("Clear Conversation"):
    st.session_state.messages = []
    st.rerun()
```

---

## 12. How to Run the Application

Make sure:

- Your virtual environment is activated.
- All required dependencies are installed.
- Your `.env` file contains a valid Groq API key.
- Your existing `faiss_index` directory is available.
- The embedding model configured in `tools.py` matches the model used to create the FAISS database.

Run the following command from the project root directory:

```bash
streamlit run app.py
```

Streamlit will start the application and provide a local URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser to use RAGBot.

---

## 13. Application Testing

After starting the application, test the following scenarios.

### Test Case 1: Knowledge Base Question

**Input:**

```text
What is the main topic discussed in the uploaded PDF?
```

**Expected Result:**

- The agent should identify that document retrieval is required.
- The knowledge-search tool should execute.
- Relevant information should be retrieved from FAISS.
- The agent should generate a final answer using the retrieved information.

### Test Case 2: Mathematical Calculation

**Input:**

```text
What is 250 multiplied by 4?
```

**Expected Result:**

- The agent should select the calculator tool.
- The calculator should execute the mathematical expression.
- The agent should return the correct result.

### Test Case 3: General Question

**Input:**

```text
What is the difference between AI and Machine Learning?
```

**Expected Result:**

- The agent should answer directly.
- No tool should be required unless the agent determines otherwise.

### Test Case 4: Follow-Up Question

**Input:**

```text
User: What is artificial intelligence?

User: What are its main applications?
```

**Expected Result:**

- The agent should retain the previous conversation context.
- It should understand that the second question refers to artificial intelligence.
- It should provide a relevant answer.

### Test Case 5: Information Not Available in the PDF

**Input:**

```text
What is the population of Mars?
```

**Expected Result:**

- The agent should not invent information from the knowledge base.
- If the requested information is not available in the retrieved documents, it should clearly communicate that limitation.
- It may answer using general knowledge if appropriate, while distinguishing it from document-based information.

### Test Case 6: Multiple Tool Usage

**Input:**

```text
Find the relevant information about a topic in my PDF and calculate 25% of the number mentioned in the document.
```

**Expected Result:**

- The agent should use knowledge search to retrieve the relevant information.
- It should use the calculator when the required number is available.
- It should combine the results into one final response.

---

## 14. Troubleshooting

### Issue 1: GROQ_API_KEY Not Found

**Possible Cause:**

The `.env` file is missing or the API key is not configured correctly.

**Solution:**

Make sure the `.env` file is located in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key_here
```

Also ensure that `load_dotenv()` is called before accessing the environment variable.

### Issue 2: Groq API Authentication Error

**Possible Cause:**

The API key is invalid, expired, or incorrectly configured.

**Solution:**

- Check the API key.
- Confirm that it is loaded from `.env`.
- Generate a new API key if necessary.

### Issue 3: FAISS Index Not Found

**Possible Cause:**

The application cannot locate the `faiss_index` directory.

**Solution:**

Make sure the directory exists in the project root:

```text
RAGBOT/
    faiss_index/
        index.faiss
        index.pkl
```

### Issue 4: Embedding Model Error

**Possible Cause:**

The configured embedding model does not match the model used to create the vector database, or the model cannot be loaded.

**Solution:**

Verify the embedding model configuration:

```python
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

Use the same model that was used when creating the FAISS index.

### Issue 5: Module Not Found

**Possible Cause:**

A required Python package is missing.

**Solution:**

Activate the virtual environment and install the missing package.

```bash
pip install package-name
```

### Issue 6: Agent Does Not Generate a Final Response

**Possible Cause:**

The model may not complete its tool-calling process within the maximum iteration limit.

**Solution:**

Check the agent execution loop, tool responses, Groq API errors, and maximum iteration setting.

### Issue 7: Irrelevant Knowledge Search Results

**Possible Cause:**

FAISS returns the nearest document chunks even when they are not sufficiently relevant to the question.

**Solution:**

Consider implementing a similarity-score threshold in the knowledge-search tool to filter out irrelevant results.

---

## 15. Important Notes

- The application uses Groq's hosted GPT-OSS 20B model.
- No local Ollama server is required.
- The existing FAISS database is reused.
- The knowledge-search tool retrieves a maximum of four chunks by default.
- The calculator uses AST-based expression evaluation rather than unrestricted `eval()`.
- The agent executes tools through a manual tool-calling loop.
- Tool results are sent back to the language model before the final response is generated.
- Conversation history is maintained using Streamlit session state.
- The application displays final assistant responses rather than raw tool-call information.
- The original `rag.py` implementation is retained, but the updated Streamlit application communicates with the agent through `agent.py`.

---

## 16. Security Considerations

- Never commit your `.env` file to a public Git repository.
- Do not expose your Groq API key in source code or screenshots.
- Keep your API key in environment variables.
- The FAISS loader uses `allow_dangerous_deserialization=True` because the index includes a pickle file. Only load FAISS index files from trusted sources.
- The calculator restricts supported AST operations and does not execute arbitrary Python code.
- Avoid exposing internal errors, API credentials, or sensitive document content to unauthorized users.

A recommended `.gitignore` configuration:

```gitignore
venv/
.env
__pycache__/
*.pyc
.streamlit/secrets.toml
```

---

## 17. Future Improvements

The application can be extended with the following features:

- Better document relevance filtering.
- Display source documents and page references separately.
- Improved conversation memory using native LangChain message history.
- Support for multiple PDF documents.
- Document upload functionality.
- Chat export functionality.
- Streaming assistant responses.
- Better tool execution logging.
- More tools, such as web search and document summarization.
- Improved error handling and API retry mechanisms.
- User authentication and conversation management.

---

## 18. Conclusion

RAGBot is an Agentic Knowledge Assistant that combines Retrieval-Augmented Generation with AI-powered tool execution.

It uses LangChain to connect the language model with custom tools, Groq to provide hosted LLM access, FAISS to retrieve information from existing PDF documents, and Streamlit to provide an interactive conversational interface.

The project demonstrates how an AI agent can independently decide when to retrieve information, perform calculations, execute tools, and generate meaningful responses based on the results.

**The main objective is to move beyond a traditional question-answering RAG system and build a conversational AI assistant capable of reasoning about user requests and using tools to accomplish tasks.**
