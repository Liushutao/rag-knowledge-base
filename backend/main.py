"""
RAG Knowledge Base Q&A System - FastAPI Backend
Author: Liushutao
"""

import os
import uuid
from datetime import datetime
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import services
from services.embeddings import EmbeddingService
from services.vectorstore import VectorStoreService
from services.llm import LLMService
from services.document_parser import DocumentParser

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

# Initialize FastAPI app
app = FastAPI(
    title="RAG Knowledge Base API",
    description="Retrieval-Augmented Generation system for intelligent Q&A",
    version="1.0.0",
    author="Liushutao"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
embedding_service = EmbeddingService(api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)
vector_store_service = VectorStoreService(persist_dir=CHROMA_PERSIST_DIR)
llm_service = LLMService(api_key=OPENAI_API_KEY, model=OPENAI_MODEL)
document_parser = DocumentParser()

# In-memory storage for document metadata
documents_db = {}


# Pydantic Models
class ChatRequest(BaseModel):
    question: str = Field(..., description="The question to ask")
    top_k: int = Field(default=5, description="Number of relevant documents to retrieve")
    conversation_id: Optional[str] = Field(None, description="Conversation ID for context")

class SourceDocument(BaseModel):
    content: str
    metadata: dict
    relevance_score: float

class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    conversation_id: str

class DocumentResponse(BaseModel):
    id: str
    filename: str
    upload_time: str
    status: str
    num_chunks: int


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0"
    }


@app.post("/api/documents/upload", response_model=DocumentResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Upload and process a document.
    Supports: PDF, TXT, MD, DOCX
    """
    # Validate file type
    allowed_extensions = {".pdf", ".txt", ".md", ".docx"}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"File type not supported. Allowed: {allowed_extensions}"
        )
    
    # Generate document ID
    doc_id = str(uuid.uuid4())
    
    # Save file temporarily
    temp_dir = Path("./uploads")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / f"{doc_id}_{file.filename}"
    
    try:
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Parse document
        text = document_parser.parse(str(temp_path), file_ext)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="Document is empty")
        
        # Split into chunks
        chunks = document_parser.chunk_text(text, chunk_size=500, overlap=50)
        
        # Generate embeddings and store in ChromaDB
        embeddings = embedding_service.get_embeddings(chunks)
        vector_store_service.add_documents(
            ids=[f"{doc_id}_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadata={
                "filename": file.filename,
                "doc_id": doc_id,
                "upload_time": datetime.utcnow().isoformat()
            }
        )
        
        # Store metadata
        documents_db[doc_id] = {
            "id": doc_id,
            "filename": file.filename,
            "upload_time": datetime.utcnow().isoformat(),
            "status": "ready",
            "num_chunks": len(chunks),
            "path": str(temp_path)
        }
        
        # Clean up temp file
        background_tasks.add_task(os.remove, temp_path)
        
        return DocumentResponse(**documents_db[doc_id])
        
    except Exception as e:
        # Cleanup on error
        if temp_path.exists():
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@app.get("/api/documents")
async def list_documents():
    """List all uploaded documents"""
    return {
        "documents": list(documents_db.values()),
        "total": len(documents_db)
    }


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its embeddings"""
    if doc_id not in documents_db:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Delete from vector store
    vector_store_service.delete_by_doc_id(doc_id)
    
    # Delete from metadata
    del documents_db[doc_id]
    
    return {"message": "Document deleted successfully", "doc_id": doc_id}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Ask a question and get an answer with source citations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    if not documents_db:
        raise HTTPException(status_code=400, detail="No documents uploaded yet")
    
    try:
        # Generate query embedding
        query_embedding = embedding_service.get_embeddings([request.question])
        
        # Retrieve relevant documents
        results = vector_store_service.query(
            query_embedding=query_embedding[0],
            n_results=request.top_k
        )
        
        if not results or not results.get("documents"):
            raise HTTPException(status_code=404, detail="No relevant documents found")
        
        # Prepare context from retrieved documents
        context_docs = []
        for i, (doc, metadata, distance) in enumerate(zip(
            results["documents"],
            results.get("metadatas", [[]] * len(results["documents"])),
            results.get("distances", [1.0] * len(results["documents"]))
        )):
            relevance_score = 1.0 - distance if distance <= 1.0 else 0.0
            context_docs.append(SourceDocument(
                content=doc[:500] + "..." if len(doc) > 500 else doc,
                metadata=metadata[0] if metadata else {},
                relevance_score=relevance_score
            ))
        
        # Build prompt for LLM
        context_text = "\n\n".join([
            f"[Source {i+1}] {doc.content}" 
            for i, doc in enumerate(context_docs)
        ])
        
        prompt = f"""Based on the following context, answer the question.

Context:
{context_text}

Question: {request.question}

Instructions:
1. Answer based ONLY on the context provided above
2. If the answer cannot be determined from the context, say so
3. Cite your sources by mentioning [Source N] in your response
4. Be precise and concise

Answer:"""
        
        # Get LLM response
        answer = llm_service.generate(prompt)
        
        # Generate conversation ID if not provided
        conversation_id = request.conversation_id or str(uuid.uuid4())
        
        return ChatResponse(
            answer=answer,
            sources=context_docs,
            conversation_id=conversation_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    print("Shutting down RAG Knowledge Base API...")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
