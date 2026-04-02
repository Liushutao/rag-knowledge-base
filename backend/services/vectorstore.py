"""
Vector Store Service - ChromaDB operations for RAG
Author: Liushutao
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional, Tuple
import numpy as np


class VectorStoreService:
    """Service for managing vector storage using ChromaDB"""
    
    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "documents"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.Client(
            Settings(
                persist_directory=persist_dir,
                anonymized_telemetry=False
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "RAG document embeddings"}
        )
    
    def add_documents(
        self,
        ids: List[str],
        documents: List[str],
        embeddings: List[List[float]],
        metadata: Dict
    ) -> bool:
        """
        Add documents to the vector store.
        
        Args:
            ids: Unique document chunk IDs
            documents: Text content of chunks
            embeddings: Vector embeddings
            metadata: Associated metadata
            
        Returns:
            Success status
        """
        try:
            # Prepare metadata list
            metadatas = [
                {**metadata, "chunk_index": i} 
                for i in range(len(documents))
            ]
            
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            return True
        except Exception as e:
            print(f"Error adding documents: {e}")
            return False
    
    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where_filter: Optional[Dict] = None
    ) -> Dict:
        """
        Query the vector store for similar documents.
        
        Args:
            query_embedding: Query vector
            n_results: Number of results to return
            where_filter: Optional metadata filter
            
        Returns:
            Query results with documents, metadata, and distances
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter
            )
            return results
        except Exception as e:
            print(f"Error querying vector store: {e}")
            return {"documents": [], "metadatas": [], "distances": []}
    
    def delete_by_doc_id(self, doc_id: str) -> bool:
        """
        Delete all chunks associated with a document ID.
        
        Args:
            doc_id: Document ID to delete
            
        Returns:
            Success status
        """
        try:
            # Get all IDs for this document
            results = self.collection.get()
            
            if not results or not results.get("ids"):
                return True
            
            # Find IDs matching this doc_id
            ids_to_delete = [
                id_val for id_val in results["ids"]
                if any(
                    m.get("doc_id") == doc_id 
                    for m in (results.get("metadatas") or [[]] * len(results["ids"]))
                )
            ]
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
            
            return True
        except Exception as e:
            print(f"Error deleting documents: {e}")
            return False
    
    def get_collection_info(self) -> Dict:
        """Get information about the collection"""
        try:
            count = self.collection.count()
            return {
                "name": self.collection_name,
                "count": count,
                "persist_dir": self.persist_dir
            }
        except Exception as e:
            return {"error": str(e)}
