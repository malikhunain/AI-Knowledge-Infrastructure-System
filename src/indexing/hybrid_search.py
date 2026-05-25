# /src/indexing/hybrid_search.py
"""
Hybrid search combining vector and keyword search
Implements FR-9: Hybrid retrieval
"""
from typing import List, Dict, Any, Optional
import logging
from collections import defaultdict

from config.settings import settings
from src.indexing.vector_store import VectorStore
from src.indexing.keyword_store import KeywordStore

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines vector and keyword search with intelligent merging
    Implements FR-9: Hybrid retrieval
    """
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        keyword_store: Optional[KeywordStore] = None,
        alpha: Optional[float] = None
    ):
        """
        Initialize hybrid retriever
        
        Args:
            vector_store: VectorStore instance
            keyword_store: KeywordStore instance
            alpha: Weight for vector vs keyword (0.0=keyword only, 1.0=vector only)
        """
        self.vector_store = vector_store or VectorStore()
        self.keyword_store = keyword_store or KeywordStore()
        self.alpha = alpha if alpha is not None else settings.HYBRID_ALPHA
        
        logger.info(f"HybridRetriever initialized with alpha={self.alpha}")
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        user_permissions: Optional[Dict[str, Any]] = None,
        strategy: str = "hybrid"
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks using hybrid search
        Implements FR-9: Hybrid retrieval, FR-12: Permission filtering
        
        Args:
            query: Search query
            top_k: Number of results to return
            user_permissions: User access filters (e.g., {"access_level": "internal"})
            strategy: "hybrid", "vector_only", "keyword_only"
            
        Returns:
            List of retrieved chunks with scores
        """
        try:
            if strategy == "vector_only":
                return await self._vector_only_search(query, top_k, user_permissions)
            elif strategy == "keyword_only":
                return await self._keyword_only_search(query, top_k, user_permissions)
            else:
                return await self._hybrid_search(query, top_k, user_permissions)
                
        except Exception as e:
            logger.error(f"Error in hybrid retrieval: {e}", exc_info=True)
            return []
    
    async def _hybrid_search(
        self,
        query: str,
        top_k: int,
        user_permissions: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Execute hybrid search combining vector and keyword results
        """
        # Fetch more results from each source to ensure good coverage
        fetch_k = min(top_k * 3, settings.TOP_K_VECTOR)
        
        # Vector search
        logger.debug(f"Performing vector search with top_k={fetch_k}")
        vector_results = await self.vector_store.search(
            query=query,
            top_k=fetch_k,
            filters=user_permissions
        )
        
        # Keyword search
        logger.debug(f"Performing keyword search with top_k={settings.TOP_K_KEYWORD}")
        keyword_results = await self.keyword_store.search(
            query=query,
            top_k=settings.TOP_K_KEYWORD,
            filters=user_permissions
        )
        
        # Merge and re-rank results
        merged_results = self._merge_results(
            vector_results,
            keyword_results,
            alpha=self.alpha
        )
        
        # Return top_k results
        final_results = merged_results[:top_k]
        
        logger.info(f"Hybrid search returned {len(final_results)} results from {len(vector_results)} vector + {len(keyword_results)} keyword")
        return final_results
    
    async def _vector_only_search(
        self,
        query: str,
        top_k: int,
        user_permissions: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Vector-only search"""
        results = await self.vector_store.search(
            query=query,
            top_k=top_k,
            filters=user_permissions
        )
        
        # Standardize format
        for result in results:
            result['final_score'] = result.get('score', 0.0)
            result['vector_score'] = result.get('score', 0.0)
            result['keyword_score'] = 0.0
        
        return results
    
    async def _keyword_only_search(
        self,
        query: str,
        top_k: int,
        user_permissions: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Keyword-only search"""
        results = await self.keyword_store.search(
            query=query,
            top_k=top_k,
            filters=user_permissions
        )
        
        # Standardize format
        for result in results:
            result['final_score'] = result.get('score', 0.0)
            result['vector_score'] = 0.0
            result['keyword_score'] = result.get('score', 0.0)
        
        return results
    
    def _merge_results(
        self,
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        alpha: float
    ) -> List[Dict[str, Any]]:
        """
        Merge and re-rank results from vector and keyword search
        Uses Reciprocal Rank Fusion (RRF) combined with score weighting
        
        Args:
            vector_results: Results from vector search
            keyword_results: Results from keyword search
            alpha: Weight for vector vs keyword
            
        Returns:
            Merged and sorted results
        """
        # Normalize scores to 0-1 range
        vector_normalized = self._normalize_scores(vector_results, 'score')
        keyword_normalized = self._normalize_scores(keyword_results, 'score')
        
        # Combine results by chunk_id
        combined = defaultdict(lambda: {
            'vector_score': 0.0,
            'keyword_score': 0.0,
            'vector_rank': None,
            'keyword_rank': None,
            'content': None,
            'metadata': {},
            'chunk_id': None
        })
        
        # Add vector results
        for rank, result in enumerate(vector_normalized, 1):
            chunk_id = result['chunk_id']
            combined[chunk_id].update({
                'chunk_id': chunk_id,
                'content': result['content'],
                'metadata': result.get('metadata', {}),
                'vector_score': result['normalized_score'],
                'vector_rank': rank
            })
        
        # Add keyword results
        for rank, result in enumerate(keyword_normalized, 1):
            chunk_id = result['chunk_id']
            entry = combined[chunk_id]
            entry['keyword_score'] = result['normalized_score']
            entry['keyword_rank'] = rank
            
            # If not in vector results, add content
            if entry['content'] is None:
                entry['content'] = result['content']
                entry['metadata'] = result.get('metadata', {})
        
        # Calculate final scores using RRF + weighted combination
        k = 60  # RRF constant
        results = []
        
        for chunk_id, data in combined.items():
            # RRF scores
            rrf_vector = 1.0 / (k + data['vector_rank']) if data['vector_rank'] else 0
            rrf_keyword = 1.0 / (k + data['keyword_rank']) if data['keyword_rank'] else 0
            
            # Weighted combination of normalized scores
            score_combined = (
                alpha * data['vector_score'] + 
                (1 - alpha) * data['keyword_score']
            )
            
            # Weighted combination of RRF scores
            rrf_combined = alpha * rrf_vector + (1 - alpha) * rrf_keyword
            
            # Final score combines both approaches
            final_score = 0.7 * score_combined + 0.3 * rrf_combined
            
            results.append({
                'chunk_id': chunk_id,
                'content': data['content'],
                'metadata': data['metadata'],
                'final_score': final_score,
                'vector_score': data['vector_score'],
                'keyword_score': data['keyword_score'],
                'in_vector_results': data['vector_rank'] is not None,
                'in_keyword_results': data['keyword_rank'] is not None
            })
        
        # Sort by final score
        results.sort(key=lambda x: x['final_score'], reverse=True)
        
        return results
    
    def _normalize_scores(
        self,
        results: List[Dict[str, Any]],
        score_key: str
    ) -> List[Dict[str, Any]]:
        """
        Normalize scores to 0-1 range using min-max normalization
        
        Args:
            results: List of results with scores
            score_key: Key containing the score
            
        Returns:
            Results with normalized scores
        """
        if not results:
            return []
        
        scores = [r.get(score_key, 0.0) for r in results]
        min_score = min(scores)
        max_score = max(scores)
        
        # Avoid division by zero
        score_range = max_score - min_score
        if score_range == 0:
            score_range = 1.0
        
        for result in results:
            original_score = result.get(score_key, 0.0)
            normalized = (original_score - min_score) / score_range
            result['normalized_score'] = normalized
        
        return results
    
    async def retrieve_by_document(
        self,
        document_id: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve all chunks for a specific document
        
        Args:
            document_id: Document ID
            top_k: Maximum chunks to return
            
        Returns:
            List of chunks
        """
        try:
            # Get from vector store (which has all chunks)
            results = await self.vector_store.search_by_document(
                document_id=document_id,
                top_k=top_k
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving document chunks: {e}")
            return []
    
    async def get_similar_chunks(
        self,
        chunk_id: str,
        top_k: int = 5,
        user_permissions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Find similar chunks to a given chunk
        
        Args:
            chunk_id: Source chunk ID
            top_k: Number of similar chunks to return
            user_permissions: Access filters
            
        Returns:
            List of similar chunks
        """
        try:
            # Get the source chunk
            source_chunks = await self.vector_store.search_by_document("", top_k=1)
            
            # For simplicity, search using the chunk content as query
            # In production, you might want to use the embedding directly
            if source_chunks:
                source_content = source_chunks[0]['content']
                results = await self.retrieve(
                    query=source_content,
                    top_k=top_k + 1,  # +1 because source will be in results
                    user_permissions=user_permissions
                )
                
                # Remove the source chunk from results
                filtered = [r for r in results if r['chunk_id'] != chunk_id]
                return filtered[:top_k]
            
            return []
            
        except Exception as e:
            logger.error(f"Error finding similar chunks: {e}")
            return []
    
    def set_alpha(self, alpha: float):
        """
        Update the alpha parameter
        
        Args:
            alpha: New alpha value (0.0 to 1.0)
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("Alpha must be between 0.0 and 1.0")
        
        self.alpha = alpha
        logger.info(f"Updated alpha to {alpha}")
    
    async def get_stats(self) -> Dict[str, Any]:
        """
        Get retrieval system statistics
        
        Returns:
            Statistics from both stores
        """
        try:
            vector_stats = await self.vector_store.get_stats()
            keyword_stats = await self.keyword_store.get_stats()
            
            return {
                "vector_store": vector_stats,
                "keyword_store": keyword_stats,
                "hybrid_alpha": self.alpha
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}