# PDF RAG API

A small FastAPI service that answers questions using content from `data/sample.pdf`. It loads and splits the PDF, creates embeddings with `sentence-transformers/all-MiniLM-L6-v2`, retrieves relevant text, and generates an answer with Gemini.

## Requirements

- Python 3.10+
- A Google Gemini API key
- The source PDF at `data/sample.pdf`

## Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root and add your API key:

```env
GOOGLE_API_KEY=your_api_key
```

## Run

Start the API from the project root:

```powershell
uvicorn main:app --reload
```

The interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Ask a question

Send a `POST` request to `/ask` with a question at least two characters long:

```json
{
  "question": "What is this document about?"
}
```

The response contains a status and the generated answer:

```json
{
  "status": "sucess 200",
  "result": "..."
}
```

The PDF is indexed in an in-memory vector store when the application starts. The index is rebuilt on each restart.
