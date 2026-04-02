# RAG Knowledge Base Q&A System

A production-ready Retrieval-Augmented Generation (RAG) system for building intelligent knowledge bases. Upload documents, ask questions, get accurate AI-powered answers with source citations.

## Features

- 📄 **Multi-format Document Support**: PDF, TXT, Markdown, DOCX
- 🔍 **Vector Similarity Search**: ChromaDB for efficient embedding storage and retrieval
- 🤖 **LLM Integration**: OpenAI GPT-compatible API support
- 💬 **Conversational Memory**: Maintains context across multiple questions
- 🌐 **Web UI**: Clean React frontend for seamless interaction
- ⚡ **FastAPI Backend**: High-performance Python API
- 📊 **Source Citations**: Precise document references for every answer

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     User Interface (React)                  │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Server (:8000)                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐   │
│  │ Document    │  │ Query       │  │ Chat            │   │
│  │ Ingestion   │  │ Processing  │  │ Endpoint        │   │
│  └─────────────┘  └─────────────┘  └─────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  ChromaDB       │ │  Embedding      │ │  LLM API        │
│  Vector Store   │ │  Model (OpenAI) │ │  (GPT-3.5/4)    │
└─────────────────┘ └─────────────────┘ └─────────────────┘
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Python 3.10+, FastAPI |
| Vector Database | ChromaDB |
| Embeddings | OpenAI text-embedding-ada-002 |
| LLM | OpenAI GPT-3.5/GPT-4 |
| Frontend | React 18, TypeScript |
| UI | TailwindCSS |
| Document Parsing | PyPDF2, python-docx |

## Installation

### Prerequisites

- Python 3.10 or higher
- Node.js 18+
- OpenAI API key

### Backend Setup

```bash
cd rag-knowledge-base/backend
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### Frontend Setup

```bash
cd rag-knowledge-base/frontend
npm install
```

## Configuration

Create `backend/.env` file:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-3.5-turbo
EMBEDDING_MODEL=text-embedding-ada-002
CHROMA_PERSIST_DIR=./chroma_db
HOST=0.0.0.0
PORT=8000
```

## Usage

### Start Backend

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Start Frontend

```bash
cd frontend
npm run dev
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/documents/upload` | Upload documents |
| GET | `/api/documents` | List uploaded documents |
| DELETE | `/api/documents/{id}` | Delete a document |
| POST | `/api/chat` | Ask a question |
| GET | `/api/health` | Health check |

### Upload Documents via API

```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -F "file=@./example.pdf"
```

### Ask Questions

```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the documents?", "top_k": 5}'
```

## Example Response

```json
{
  "answer": "Based on the uploaded documents, the main topic is...",
  "sources": [
    {
      "content": "...",
      "metadata": {"source": "document.pdf", "page": 1},
      "relevance_score": 0.92
    }
  ],
  "conversation_id": "conv_abc123"
}
```

## Project Structure

```
rag-knowledge-base/
├── backend/
│   ├── main.py              # FastAPI application
│   ├── requirements.txt     # Python dependencies
│   ├── .env                 # Environment variables
│   ├── routers/
│   │   ├── documents.py     # Document management endpoints
│   │   └── chat.py          # Chat endpoint
│   ├── services/
│   │   ├── embeddings.py    # Embedding generation
│   │   ├── vectorstore.py   # ChromaDB operations
│   │   └── llm.py           # LLM integration
│   └── utils/
│       └── document_parser.py
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   └── services/
│   └── package.json
├── docs/
│   └── architecture.md
└── README.md
```

## API Documentation

Once running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## License

MIT License

## Author

**Liushutao** - Full-stack Developer
- GitHub: [@Liushutao](https://github.com/Liushutao)
- Email: bugliu2604@gmail.com

Built with FastAPI, ChromaDB, and OpenAI.
