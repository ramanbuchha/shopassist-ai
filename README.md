# ShopAssist AI

An e-commerce FAQ assistant built with a retrieval-augmented LangGraph workflow, Groq LLM inference, and a Streamlit chat UI.

## Project Overview

ShopAssist AI answers common e-commerce support questions such as shipping, returns, refunds, cancellations, payments, exchange, tracking, and support escalation.

The assistant combines:

- Intent routing (`retrieve`, `tool`, `skip`)
- Retrieval from a local policy knowledge base (`data/kb_docs.json`)
- Session memory for lightweight personalization (user name memory per thread)
- A tool route for current date/time
- Response faithfulness scoring with retry logic
- Streamlit interface for interactive chat

## Key Features

- RAG pipeline with vector search using ChromaDB
- Embeddings via `all-MiniLM-L6-v2` (SentenceTransformers)
- LLM inference using Groq model `llama-3.1-8b-instant`
- Conversation state managed with LangGraph
- Checkpoint memory with per-thread context isolation
- Prompt-injection guardrails for system prompt exposure attempts
- Out-of-scope fallback for unknown questions

## Tech Stack

- Python 3.10+
- LangGraph
- Groq Python SDK
- ChromaDB
- SentenceTransformers
- Streamlit
- python-dotenv

## Repository Structure

```text
shopassist-ai/
|-- agent.py                  # Core LangGraph agent pipeline
|-- capstone_streamlit.py     # Streamlit chat application
|-- data/
|   `-- kb_docs.json          # FAQ/policy knowledge base documents
|-- test/
|   |-- test_kb.py            # KB loading sanity checks
|   |-- test_retrieval.py     # Embedding + retrieval checks
|   `-- test_llm.py           # Groq connectivity check
|-- test_agent_setup.py       # Agent import/setup check
|-- test_graph.py             # Single query graph run check
|-- test_memory_tool.py       # Memory + tool route behavior check
|-- test_cases.py             # End-to-end scenario tests
|-- capstone.ipynb            # Notebook experimentation
|-- requirements.txt          # Dependency list (currently empty)
`-- README.md
```

## How It Works

`agent.py` builds a LangGraph with these stages:

1. `memory_node`
- Stores user messages
- Extracts and remembers user name from phrases like `My name is ...`
- Keeps recent conversation window

2. `router_node`
- Uses LLM-based routing:
  - `retrieve`: FAQ/policy questions
  - `tool`: current date/time requests
  - `skip`: memory/social/simple conversational queries

3. `retrieval_node` (for `retrieve`)
- Embeds user query
- Retrieves top-3 KB chunks from Chroma collection

4. `tool_node` (for `tool`)
- Returns formatted local current date/time

5. `answer_node`
- Handles special cases (name recall, prompt-injection refusal, unknown fallback)
- Generates response grounded in retrieved context/tool output/history

6. `eval_node`
- Scores faithfulness of answer against retrieved context
- If low score (`< 0.7`) and retry budget remains, routes back to `answer_node`

7. `save_node`
- Appends assistant response to message history

The public helper:

- `ask(question: str, thread_id: str = "default-thread") -> dict`

returns full state containing answer, route, faithfulness, sources, and memory state.

## Knowledge Base

The knowledge base (`data/kb_docs.json`) contains policy documents including:

- Shipping policy
- Delivery timelines
- Return policy
- Refund policy
- Cancellation policy
- Payment methods / COD
- Warranty and replacement
- Order tracking and support
- Damaged/wrong product policy
- Exchange policy

Each item has:

- `id`
- `topic`
- `text`

## Setup Instructions

### 1) Clone and enter project

```powershell
git clone <your-repo-url>
cd shopassist-ai
```

### 2) Create and activate virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3) Install dependencies

`requirements.txt` is currently empty, so install required packages manually:

```powershell
pip install langgraph groq chromadb sentence-transformers streamlit python-dotenv
```

### 4) Configure environment variables

Create `.env` in project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Run the Application

Start Streamlit UI:

```powershell
streamlit run capstone_streamlit.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

## Programmatic Usage

Minimal Python usage:

```python
from agent import ask

result = ask("What is your return policy?", thread_id="demo-thread")
print(result["answer"])
print(result["route"])
print(result["sources"])
```

## Testing

Run from project root unless noted.

### Quick sanity checks

```powershell
python test_agent_setup.py
python test_graph.py
python test_memory_tool.py
python test_cases.py
```

### Tests inside `test/` folder

These scripts use relative paths like `../data/kb_docs.json`, so run them from inside `test`:

```powershell
cd test
python test_kb.py
python test_retrieval.py
python test_llm.py
cd ..
```

## Configuration Notes

- Model is hardcoded in `agent.py` as `llama-3.1-8b-instant`
- Embedding model is `all-MiniLM-L6-v2`
- Retrieval top-k is set to `3`
- Faithfulness threshold is `0.7`
- Max evaluation retries is `2`
- Message window keeps recent 6 messages

## Limitations

- KB is static JSON loaded at startup
- Chroma collection is in-memory (non-persistent in current implementation)
- No authentication or multi-user backend storage
- Prompt rules are policy-focused and not designed for open-domain QA
- `requirements.txt` should be populated for reproducible installs

## Troubleshooting

- `GROQ_API_KEY` missing:
  - Add `.env` with valid key and restart app
- Slow first run:
  - SentenceTransformer model download may take time
- Empty/weak answers:
  - Ensure relevant policy exists in `data/kb_docs.json`
- Path errors in `test/` scripts:
  - Execute those scripts from inside `test` directory
- Streamlit import/runtime issues:
  - Verify virtual environment is active and dependencies are installed

## Future Improvements

- Persist vector DB to disk
- Add structured tool integrations (order lookup, shipment status APIs)
- Add confidence/explanation UI fields
- Add proper unit tests with `pytest`
- Populate and lock `requirements.txt`
- Add Docker support and deployment guide

## License

Add your preferred license here (for example, MIT).
