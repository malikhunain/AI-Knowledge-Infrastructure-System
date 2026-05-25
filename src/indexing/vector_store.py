# /src/indexing/vector_store.py
"""
Vector store implementation for semantic search
Implements FR-7: Vector indexing
"""
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import logging
import numpy as np

from config.settings import settings
from src.processing.chunker import Chunk

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Vector database interface using ChromaDB
    Implements FR-7: Vector indexing for semantic search
    """
    
    def __init__(self):
        """Initialize vector store with ChromaDB"""
        # Initialize ChromaDB client
        if settings.VECTOR_DB_TYPE == "chroma":
            self.client = chromadb.HttpClient(
                host=settings.CHROMA_HOST,
                port=settings.CHROMA_PORT,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
        else:
            raise ValueError(f"Unsupported vector DB: {settings.VECTOR_DB_TYPE}")
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        
        logger.info(f"VectorStore initialized with {self.collection.count()} embeddings")
    
    def _get_or_create_collection(self):
        """Get or create ChromaDB collection"""
        try:
            collection = self.client.get_or_create_collection(
                name="akis_embeddings",
                metadata={
                    "description": "AKIS document embeddings",
                    "embedding_model": settings.EMBEDDING_MODEL,
                    "dimension": settings.EMBEDDING_DIMENSION
                }
            )
            return collection
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
    
    async def add_chunks(self, chunks: List[Chunk]) -> bool:
        """
        Add document chunks to vector store
        Implements FR-7: Vector indexing
        
        Args:
            chunks: List of Chunk objects to index
            
        Returns:
            True if successful
        """
        if not chunks:
            logger.warning("No chunks to add to vector store")
            return False
        
        try:
            # Generate embeddings for all chunks
            logger.info(f"Generating embeddings for {len(chunks)} chunks")
            texts = [chunk.content for chunk in chunks]
            embeddings = self.embedding_model.encode(
                texts,
                show_progress_bar=len(chunks) > 10,
                convert_to_numpy=True
            )
            
            # Prepare data for ChromaDB
            ids = [chunk.chunk_id for chunk in chunks]
            metadatas = [
                {
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "source_system": chunk.source_system,
                    "doc_type": chunk.doc_type.value,
                    "access_level": chunk.access_level,
                    "author": chunk.author or "unknown",
                    "created_at": chunk.created_at.isoformat() if chunk.created_at else "",
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                }
                for chunk in chunks
            ]
            
            # Add to ChromaDB in batches
            batch_size = 100
            for i in range(0, len(chunks), batch_size):
                batch_end = min(i + batch_size, len(chunks))
                
                self.collection.add(
                    embeddings=embeddings[i:batch_end].tolist(),
                    documents=texts[i:batch_end],
                    metadatas=metadatas[i:batch_end],
                    ids=ids[i:batch_end]
                )
                
                logger.debug(f"Added batch {i//batch_size + 1}: {batch_end - i} chunks")
            
            logger.info(f"Successfully added {len(chunks)} chunks to vector store")
            return True
            
        except Exception as e:
            logger.error(f"Error adding chunks to vector store: {e}", exc_info=True)
            return False
    
    async def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Semantic search using vector similarity
        Implements FR-7: Vector search
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filters: Metadata filters (e.g., {"access_level": "public"})
            
        Returns:
            List of search results with scores
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])[0]
            
            # Build where clause for filters
            where_clause = self._build_where_clause(filters) if filters else None
            
            # Search ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            if results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    formatted_results.append({
                        'chunk_id': results['ids'][0][i],
                        'content': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i],
                        'score': 1 / (1 + results['distances'][0][i])  # Convert distance to similarity
                    })
            
            logger.info(f"Vector search returned {len(formatted_results)} results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in vector search: {e}", exc_info=True)
            return []
    
    async def search_by_document(
        self,
        document_id: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get all chunks for a specific document
        
        Args:
            document_id: Document ID
            top_k: Maximum chunks to return
            
        Returns:
            List of chunks for the document
        """
        try:
            results = self.collection.get(
                where={"document_id": document_id},
                limit=top_k,
                include=["documents", "metadatas"]
            )
            
            formatted_results = []
            if results['ids']:
                for i in range(len(results['ids'])):
                    formatted_results.append({
                        'chunk_id': results['ids'][i],
                        'content': results['documents'][i],
                        'metadata': results['metadatas'][i],
                        'score': 1.0
                    })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error getting document chunks: {e}")
            return []
    
    async def delete_chunks(self, chunk_ids: List[str]) -> bool:
        """
        Delete chunks from vector store
        
        Args:
            chunk_ids: List of chunk IDs to delete
            
        Returns:
            True if successful
        """
        try:
            if not chunk_ids:
                return True
            
            self.collection.delete(ids=chunk_ids)
            logger.info(f"Deleted {len(chunk_ids)} chunks from vector store")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting chunks: {e}")
            return False
    
    async def delete_document(self, document_id: str) -> bool:
        """
        Delete all chunks for a document
        
        Args:
            document_id: Document ID
            
        Returns:
            True if successful
        """
        try:
            self.collection.delete(
                where={"document_id": document_id}
            )
            logger.info(f"Deleted all chunks for document {document_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document chunks: {e}")
            return False
    
    async def update_chunk(self, chunk: Chunk) -> bool:
        """
        Update a chunk in the vector store
        
        Args:
            chunk: Updated chunk
            
        Returns:
            True if successful
        """
        try:
            # Delete old version
            await self.delete_chunks([chunk.chunk_id])
            
            # Add new version
            return await self.add_chunks([chunk])
            
        except Exception as e:
            logger.error(f"Error updating chunk: {e}")
            return False
    
    def _build_where_clause(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Build ChromaDB where clause from filters
        Implements FR-12: Permission filtering
        
        Args:
            filters: Filter dictionary
            
        Returns:
            ChromaDB where clause
        """
        where_clause = {}
        
        # Support common filter patterns
        if "access_level" in filters:
            where_clause["access_level"] = filters["access_level"]
        
        if "source_system" in filters:
            where_clause["source_system"] = filters["source_system"]
        
        if "doc_type" in filters:
            where_clause["doc_type"] = filters["doc_type"]
        
        # Support $in operator for multiple values
        if "access_levels" in filters:
            where_clause["access_level"] = {"$in": filters["access_levels"]}
        
        return where_clause
    
    async def get_stats(self) -> Dict[str, Any]:
        """
        Get vector store statistics
        
        Returns:
            Statistics dictionary
        """
        try:
            count = self.collection.count()
            
            return {
                "total_embeddings": count,
                "collection_name": self.collection.name,
                "embedding_model": settings.EMBEDDING_MODEL,
                "embedding_dimension": settings.EMBEDDING_DIMENSION
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    async def reset(self) -> bool:
        """
        Reset vector store (delete all data)
        WARNING: Use with caution!
        
        Returns:
            True if successful
        """
        try:
            self.client.delete_collection(name="akis_embeddings")
            self.collection = self._get_or_create_collection()
            logger.warning("Vector store reset completed")
            return True
            
        except Exception as e:
            logger.error(f"Error resetting vector store: {e}")
            return False