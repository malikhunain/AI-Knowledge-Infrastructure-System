# /src/indexing/qdrant_store.py
"""
Qdrant vector store implementation
Replaces ChromaDB with production-grade Qdrant
Implements FR-7: Vector indexing with Qdrant
"""
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, 
    FieldCondition, MatchValue, SearchRequest
)
from sentence_transformers import SentenceTransformer
import logging
import uuid

from config.settings import settings
from src.processing.chunker import Chunk

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """
    Qdrant-based vector store for semantic search
    Implements FR-7: Vector indexing with Qdrant (Rust-based, production-grade)
    """
    
    COLLECTION_NAME = "akis_embeddings"
    
    def __init__(self):
        """Initialize Qdrant client and embedding model"""
        # Initialize Qdrant client
        self.client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            timeout=30
        )
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Create collection if not exists
        self._ensure_collection()
        
        logger.info(f"QdrantVectorStore initialized (dimension={self.embedding_dim})")
    
    def _ensure_collection(self):
        """Create Qdrant collection if it doesn't exist"""
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            exists = any(c.name == self.COLLECTION_NAME for c in collections)
            
            if not exists:
                # Create collection with optimal settings
                self.client.create_collection(
                    collection_name=self.COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE  # Cosine similarity for semantic search
                    )
                )
                logger.info(f"Created Qdrant collection: {self.COLLECTION_NAME}")
            else:
                logger.info(f"Qdrant collection exists: {self.COLLECTION_NAME}")
                
        except Exception as e:
            logger.error(f"Error ensuring collection: {e}")
            raise
    
    async def add_chunks(self, chunks: List[Chunk]) -> bool:
        """
        Add document chunks to Qdrant
        Implements FR-7: Vector indexing
        
        Args:
            chunks: List of Chunk objects to index
            
        Returns:
            True if successful
        """
        if not chunks:
            logger.warning("No chunks to add to Qdrant")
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
            
            # Prepare points for Qdrant
            points = []
            for i, chunk in enumerate(chunks):
                # Prepare payload (metadata)
                payload = {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "content": chunk.content,
                    "chunk_index": chunk.chunk_index,
                    "source_system": chunk.source_system,
                    "doc_type": chunk.doc_type.value,
                    "access_level": chunk.access_level,
                    "author": chunk.author or "unknown",
                    "created_at": chunk.created_at.isoformat() if chunk.created_at else None,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                }
                
                # Add custom metadata if present
                if chunk.metadata:
                    payload["metadata"] = chunk.metadata
                
                # Create point
                point = PointStruct(
                    id=str(uuid.uuid4()),  # Qdrant requires UUID or int
                    vector=embeddings[i].tolist(),
                    payload=payload
                )
                points.append(point)
            
            # Upload to Qdrant in batches
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.client.upsert(
                    collection_name=self.COLLECTION_NAME,
                    points=batch
                )
                logger.debug(f"Uploaded batch {i//batch_size + 1}: {len(batch)} points")
            
            logger.info(f"Successfully added {len(chunks)} chunks to Qdrant")
            return True
            
        except Exception as e:
            logger.error(f"Error adding chunks to Qdrant: {e}", exc_info=True)
            return False
    
    async def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Semantic search using vector similarity
        Implements FR-7: Vector search, FR-12: Permission filtering
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filters: Metadata filters (e.g., {"access_level": "internal"})
            
        Returns:
            List of search results with scores
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])[0]
            
            # Build Qdrant filter
            qdrant_filter = self._build_filter(filters) if filters else None
            
            # Search in Qdrant
            search_results = self.client.search(
                collection_name=self.COLLECTION_NAME,
                query_vector=query_embedding.tolist(),
                limit=top_k,
                query_filter=qdrant_filter,
                with_payload=True,
                with_vectors=False  # Don't return vectors to save bandwidth
            )
            
            # Format results
            formatted_results = []
            for result in search_results:
                formatted_results.append({
                    'chunk_id': result.payload.get('chunk_id'),
                    'content': result.payload.get('content'),
                    'metadata': {
                        'document_id': result.payload.get('document_id'),
                        'source_system': result.payload.get('source_system'),
                        'doc_type': result.payload.get('doc_type'),
                        'access_level': result.payload.get('access_level'),
                        'author': result.payload.get('author'),
                        'chunk_index': result.payload.get('chunk_index'),
                    },
                    'score': result.score,  # Cosine similarity (0-1, higher is better)
                })
            
            logger.info(f"Qdrant search returned {len(formatted_results)} results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in Qdrant search: {e}", exc_info=True)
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
            # Search with document_id filter
            search_results = self.client.scroll(
                collection_name=self.COLLECTION_NAME,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                ),
                limit=top_k,
                with_payload=True,
                with_vectors=False
            )
            
            # Format results
            formatted_results = []
            for result in search_results[0]:  # scroll returns (points, next_page_offset)
                formatted_results.append({
                    'chunk_id': result.payload.get('chunk_id'),
                    'content': result.payload.get('content'),
                    'metadata': result.payload,
                    'score': 1.0
                })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error getting document chunks: {e}")
            return []
    
    async def delete_chunks(self, chunk_ids: List[str]) -> bool:
        """
        Delete chunks from Qdrant
        
        Args:
            chunk_ids: List of chunk IDs to delete
            
        Returns:
            True if successful
        """
        try:
            if not chunk_ids:
                return True
            
            # Delete by chunk_id filter
            self.client.delete(
                collection_name=self.COLLECTION_NAME,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="chunk_id",
                            match=MatchValue(value=chunk_id)
                        )
                        for chunk_id in chunk_ids
                    ]
                )
            )
            
            logger.info(f"Deleted {len(chunk_ids)} chunks from Qdrant")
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
            self.client.delete(
                collection_name=self.COLLECTION_NAME,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                )
            )
            
            logger.info(f"Deleted all chunks for document {document_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document chunks: {e}")
            return False
    
    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        """
        Build Qdrant filter from dictionary
        Implements FR-12: Permission filtering
        
        Args:
            filters: Filter dictionary
            
        Returns:
            Qdrant Filter object
        """
        conditions = []
        
        # Support common filter patterns
        if "access_level" in filters:
            conditions.append(
                FieldCondition(
                    key="access_level",
                    match=MatchValue(value=filters["access_level"])
                )
            )
        
        if "source_system" in filters:
            conditions.append(
                FieldCondition(
                    key="source_system",
                    match=MatchValue(value=filters["source_system"])
                )
            )
        
        if "doc_type" in filters:
            conditions.append(
                FieldCondition(
                    key="doc_type",
                    match=MatchValue(value=filters["doc_type"])
                )
            )
        
        # Support multiple values with list
        if "access_levels" in filters:
            conditions.append(
                FieldCondition(
                    key="access_level",
                    match=MatchValue(value=filters["access_levels"], any=True)
                )
            )
        
        return Filter(must=conditions) if conditions else None
    
    async def get_stats(self) -> Dict[str, Any]:
        """
        Get Qdrant collection statistics
        
        Returns:
            Statistics dictionary
        """
        try:
            collection_info = self.client.get_collection(self.COLLECTION_NAME)
            
            return {
                "total_embeddings": collection_info.points_count,
                "collection_name": self.COLLECTION_NAME,
                "embedding_model": settings.EMBEDDING_MODEL,
                "embedding_dimension": self.embedding_dim,
                "vectors_count": collection_info.vectors_count,
                "indexed_vectors_count": collection_info.indexed_vectors_count,
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    async def reset(self) -> bool:
        """
        Reset collection (delete all data)
        WARNING: Use with caution!
        
        Returns:
            True if successful
        """
        try:
            self.client.delete_collection(self.COLLECTION_NAME)
            self._ensure_collection()
            logger.warning("Qdrant collection reset completed")
            return True
            
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            return False