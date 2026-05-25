# /src/query/llamaindex_retriever.py
"""
LlamaIndex-based retrieval engine
Implements FR-9: Hybrid retrieval with LlamaIndex orchestration
"""
from typing import List, Dict, Any, Optional
from llama_index.core import (
    VectorStoreIndex,
    ServiceContext,
    StorageContext,
    Document as LlamaDocument
)
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import SimilarityPostprocessor, MetadataReplacementPostProcessor
import logging

from config.settings import settings
from src.indexing.qdrant_store import QdrantVectorStore as CustomQdrantStore
from src.indexing.keyword_store import KeywordStore
from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)


class LlamaIndexRetriever:
    """
    LlamaIndex-based retrieval engine
    Orchestrates hybrid search with advanced retrieval strategies
    Implements FR-9: Hybrid retrieval
    """
    
    def __init__(
        self,
        use_hybrid: bool = True,
        similarity_top_k: int = 10
    ):
        """
        Initialize LlamaIndex retriever
        
        Args:
            use_hybrid: Enable hybrid search (vector + keyword)
            similarity_top_k: Number of results to retrieve
        """
        self.use_hybrid = use_hybrid
        self.similarity_top_k = similarity_top_k
        
        # Initialize Qdrant client for LlamaIndex
        self.qdrant_client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT
        )
        
        # Initialize embedding model for LlamaIndex
        self.embed_model = HuggingFaceEmbedding(
            model_name=settings.EMBEDDING_MODEL
        )
        
        # Initialize keyword store for hybrid search
        if use_hybrid:
            self.keyword_store = KeywordStore()
        
        # Setup LlamaIndex components
        self._setup_index()
        
        logger.info(f"LlamaIndexRetriever initialized (hybrid={use_hybrid})")
    
    def _setup_index(self):
        """Setup LlamaIndex with Qdrant vector store"""
        try:
            # Create Qdrant vector store for LlamaIndex
            self.vector_store = QdrantVectorStore(
                client=self.qdrant_client,
                collection_name="akis_embeddings"
            )
            
            # Create storage context
            self.storage_context = StorageContext.from_defaults(
                vector_store=self.vector_store
            )
            
            # Create service context with embedding model
            self.service_context = ServiceContext.from_defaults(
                embed_model=self.embed_model,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP
            )
            
            # Create or load index
            try:
                self.index = VectorStoreIndex.from_vector_store(
                    vector_store=self.vector_store,
                    service_context=self.service_context
                )
                logger.info("Loaded existing LlamaIndex")
            except Exception:
                # Create empty index if doesn't exist
                self.index = VectorStoreIndex(
                    [],
                    storage_context=self.storage_context,
                    service_context=self.service_context
                )
                logger.info("Created new LlamaIndex")
                
        except Exception as e:
            logger.error(f"Error setting up LlamaIndex: {e}")
            raise
    
    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        strategy: str = "hybrid"
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks using LlamaIndex
        Implements FR-9: Hybrid retrieval, FR-12: Permission filtering
        
        Args:
            query: Search query
            top_k: Number of results (defaults to similarity_top_k)
            filters: Metadata filters for permissions
            strategy: "hybrid", "vector_only", "keyword_only"
            
        Returns:
            List of retrieved chunks with scores
        """
        top_k = top_k or self.similarity_top_k
        
        try:
            if strategy == "keyword_only":
                return await self._keyword_only_search(query, top_k, filters)
            elif strategy == "vector_only":
                return await self._vector_only_search(query, top_k, filters)
            else:
                return await self._hybrid_search(query, top_k, filters)
                
        except Exception as e:
            logger.error(f"Error in LlamaIndex retrieval: {e}", exc_info=True)
            return []
    
    async def _vector_only_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Vector-only search using LlamaIndex
        """
        try:
            # Create retriever
            retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=top_k,
                # TODO: Add filter support when LlamaIndex improves Qdrant filtering
            )
            
            # Retrieve nodes
            nodes = retriever.retrieve(query)
            
            # Format results
            results = []
            for node in nodes:
                results.append({
                    'chunk_id': node.node.metadata.get('chunk_id'),
                    'content': node.node.text,
                    'metadata': node.node.metadata,
                    'score': node.score,
                    'final_score': node.score,
                    'vector_score': node.score,
                    'keyword_score': 0.0
                })
            
            # Apply manual filtering if needed (until LlamaIndex improves)
            if filters:
                results = self._apply_filters(results, filters)
            
            logger.info(f"Vector search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error in vector search: {e}")
            return []
    
    async def _keyword_only_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Keyword-only search"""
        if not self.use_hybrid:
            logger.warning("Hybrid mode disabled, keyword search not available")
            return []
        
        results = await self.keyword_store.search(
            query=query,
            top_k=top_k,
            filters=filters
        )
        
        # Standardize format
        for result in results:
            result['final_score'] = result.get('score', 0.0)
            result['vector_score'] = 0.0
            result['keyword_score'] = result.get('score', 0.0)
        
        return results
    
    async def _hybrid_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining LlamaIndex vector search with keyword search
        """
        # Get vector results
        vector_results = await self._vector_only_search(query, top_k * 2, filters)
        
        # Get keyword results
        keyword_results = await self._keyword_only_search(
            query, 
            settings.TOP_K_KEYWORD,
            filters
        )
        
        # Merge results using RRF
        merged_results = self._merge_with_rrf(
            vector_results,
            keyword_results,
            alpha=settings.HYBRID_ALPHA
        )
        
        # Return top_k
        final_results = merged_results[:top_k]
        
        logger.info(
            f"Hybrid search returned {len(final_results)} results "
            f"from {len(vector_results)} vector + {len(keyword_results)} keyword"
        )
        return final_results
    
    def _merge_with_rrf(
        self,
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        alpha: float,
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Merge results using Reciprocal Rank Fusion
        
        Args:
            vector_results: Vector search results
            keyword_results: Keyword search results
            alpha: Weight for vector vs keyword
            k: RRF constant
            
        Returns:
            Merged and ranked results
        """
        from collections import defaultdict
        
        # Combine by chunk_id
        combined = defaultdict(lambda: {
            'vector_rank': None,
            'keyword_rank': None,
            'vector_score': 0.0,
            'keyword_score': 0.0,
            'content': None,
            'metadata': {},
            'chunk_id': None
        })
        
        # Add vector results
        for rank, result in enumerate(vector_results, 1):
            chunk_id = result['chunk_id']
            combined[chunk_id].update({
                'chunk_id': chunk_id,
                'content': result['content'],
                'metadata': result.get('metadata', {}),
                'vector_score': result.get('score', 0.0),
                'vector_rank': rank
            })
        
        # Add keyword results
        for rank, result in enumerate(keyword_results, 1):
            chunk_id = result['chunk_id']
            entry = combined[chunk_id]
            entry['keyword_score'] = result.get('score', 0.0)
            entry['keyword_rank'] = rank
            
            if entry['content'] is None:
                entry['content'] = result['content']
                entry['metadata'] = result.get('metadata', {})
        
        # Calculate RRF scores
        results = []
        for chunk_id, data in combined.items():
            rrf_vector = 1.0 / (k + data['vector_rank']) if data['vector_rank'] else 0
            rrf_keyword = 1.0 / (k + data['keyword_rank']) if data['keyword_rank'] else 0
            
            # Weighted RRF
            final_score = alpha * rrf_vector + (1 - alpha) * rrf_keyword
            
            results.append({
                'chunk_id': chunk_id,
                'content': data['content'],
                'metadata': data['metadata'],
                'final_score': final_score,
                'vector_score': data['vector_score'],
                'keyword_score': data['keyword_score']
            })
        
        # Sort by final score
        results.sort(key=lambda x: x['final_score'], reverse=True)
        
        return results
    
    def _apply_filters(
        self,
        results: List[Dict[str, Any]],
        filters: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Apply metadata filters to results
        Implements FR-12: Permission filtering
        """
        filtered = []
        
        for result in results:
            metadata = result.get('metadata', {})
            
            # Check each filter
            passes = True
            for key, value in filters.items():
                if key in metadata and metadata[key] != value:
                    passes = False
                    break
            
            if passes:
                filtered.append(result)
        
        return filtered
    
    async def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Add documents to LlamaIndex
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            True if successful
        """
        try:
            # Convert to LlamaIndex documents
            llama_docs = []
            for doc in documents:
                llama_doc = LlamaDocument(
                    text=doc['content'],
                    metadata=doc.get('metadata', {}),
                    id_=doc.get('id')
                )
                llama_docs.append(llama_doc)
            
            # Add to index
            for doc in llama_docs:
                self.index.insert(doc)
            
            logger.info(f"Added {len(llama_docs)} documents to LlamaIndex")
            return True
            
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            return False
    
    def create_query_engine(
        self,
        response_mode: str = "compact",
        use_postprocessors: bool = True
    ):
        """
        Create LlamaIndex query engine for end-to-end RAG
        
        Args:
            response_mode: Response synthesis mode
            use_postprocessors: Enable result post-processing
            
        Returns:
            QueryEngine instance
        """
        # Create retriever
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=self.similarity_top_k
        )
        
        # Setup post-processors
        postprocessors = []
        if use_postprocessors:
            # Filter by similarity threshold
            postprocessors.append(
                SimilarityPostprocessor(similarity_cutoff=0.3)
            )
        
        # Create query engine
        query_engine = RetrieverQueryEngine(
            retriever=retriever,
            node_postprocessors=postprocessors,
            response_mode=response_mode
        )
        
        return query_engine