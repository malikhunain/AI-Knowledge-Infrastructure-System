# /src/query/qrchestrator.py
"""
Query orchestration system
Implements complete query flow: retrieval → generation → response
"""
from typing import Dict, Any, Optional, List
import time
import logging

from src.query.llamaindex_retriever import LlamaIndexRetriever
from src.llm.answer_generator import AnswerGenerator, RetrievalContext
from src.llm.clients import LLMFactory
from src.llm.base import GeneratedAnswer
from src.indexing.keyword_store import KeywordStore

logger = logging.getLogger(__name__)


class QueryOrchestrator:
    """
    Orchestrates complete query pipeline
    Implements FR-10, FR-11, FR-12: Query handling with permission filtering
    """
    
    def __init__(
        self,
        use_hybrid: bool = True,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None
    ):
        """
        Initialize query orchestrator
        
        Args:
            use_hybrid: Enable hybrid search
            llm_provider: LLM provider override
            llm_model: LLM model override
        """
        # Initialize retriever with LlamaIndex
        self.retriever = LlamaIndexRetriever(use_hybrid=use_hybrid)
        
        # Initialize LLM
        self.llm = LLMFactory.create_llm(
            provider=llm_provider,
            model=llm_model
        )
        
        # Initialize answer generator
        self.answer_generator = AnswerGenerator(llm=self.llm)
        
        # Initialize keyword store for query expansion
        self.keyword_store = KeywordStore()
        
        logger.info("QueryOrchestrator initialized")
    
    async def query(
        self,
        query_text: str,
        user_permissions: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
        strategy: str = "hybrid",
        expand_query: bool = True
    ) -> Dict[str, Any]:
        """
        Process complete query pipeline
        Implements FR-10, FR-11, FR-12, FR-13, FR-14, FR-15
        
        Args:
            query_text: User query
            user_permissions: User access filters (FR-12)
            top_k: Number of chunks to retrieve
            strategy: Retrieval strategy ("hybrid", "vector_only", "keyword_only")
            expand_query: Enable query expansion (FR-11)
            
        Returns:
            Complete query response with answer and metadata
        """
        start_time = time.time()
        
        try:
            # Step 1: Query rewriting/expansion (FR-11)
            processed_query = query_text
            if expand_query:
                processed_query = await self._expand_query(query_text)
                logger.debug(f"Expanded query: {processed_query}")
            
            # Step 2: Retrieve relevant chunks (FR-9, FR-12)
            retrieval_start = time.time()
            retrieved_chunks = await self.retriever.retrieve(
                query=processed_query,
                top_k=top_k,
                filters=user_permissions,
                strategy=strategy
            )
            retrieval_time_ms = int((time.time() - retrieval_start) * 1000)
            
            logger.info(f"Retrieved {len(retrieved_chunks)} chunks in {retrieval_time_ms}ms")
            
            # Step 3: Build retrieval context
            context = RetrievalContext(
                chunks=retrieved_chunks,
                query=query_text,
                total_chunks_available=len(retrieved_chunks),
                retrieval_time_ms=retrieval_time_ms
            )
            
            # Step 4: Generate answer with citations (FR-13, FR-14, FR-15)
            generation_start = time.time()
            answer = await self.answer_generator.generate_answer(
                query=query_text,
                retrieval_context=context
            )
            generation_time_ms = int((time.time() - generation_start) * 1000)
            
            # Step 5: Build complete response
            total_time_ms = int((time.time() - start_time) * 1000)
            
            response = {
                "query": query_text,
                "answer": answer.answer,
                "citations": [
                    {
                        "source_id": c.source_id,
                        "source_title": c.source_title,
                        "source_system": c.source_system,
                        "relevance_score": c.relevance_score,
                        "excerpt": c.excerpt,
                        "chunk_id": c.chunk_id
                    }
                    for c in answer.citations
                ],
                "confidence": answer.confidence,
                "has_sufficient_context": answer.has_sufficient_context,
                "is_reliable": answer.is_reliable,
                "metadata": {
                    "retrieval_time_ms": retrieval_time_ms,
                    "generation_time_ms": generation_time_ms,
                    "total_time_ms": total_time_ms,
                    "chunks_retrieved": len(retrieved_chunks),
                    "tokens_used": answer.tokens_used,
                    "llm_provider": self.llm.get_provider_name(),
                    "llm_model": self.llm.model_name,
                    "retrieval_strategy": strategy,
                    "query_expanded": expand_query and processed_query != query_text
                }
            }
            
            logger.info(
                f"Query completed in {total_time_ms}ms "
                f"(confidence: {answer.confidence:.2f})"
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}", exc_info=True)
            return self._build_error_response(query_text, str(e))
    
    async def _expand_query(self, query: str) -> str:
        """
        Expand query with synonyms and related terms
        Implements FR-11: Query rewriting
        
        Simple implementation - can be enhanced with:
        - Synonym expansion
        - Spelling correction
        - Entity extraction
        - Historical query analysis
        """
        # For now, just return original query
        # TODO: Implement advanced query expansion
        
        # Basic query cleaning
        query = query.strip()
        
        # Remove common filler words for better matching
        # but keep them for LLM understanding
        return query
    
    def _build_error_response(self, query: str, error: str) -> Dict[str, Any]:
        """Build error response"""
        return {
            "query": query,
            "answer": f"I encountered an error processing your query: {error}",
            "citations": [],
            "confidence": 0.0,
            "has_sufficient_context": False,
            "is_reliable": False,
            "metadata": {
                "error": error,
                "total_time_ms": 0,
                "chunks_retrieved": 0
            }
        }
    
    async def get_similar_documents(
        self,
        document_id: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find documents similar to given document
        
        Args:
            document_id: Source document ID
            top_k: Number of similar documents
            
        Returns:
            List of similar documents
        """
        try:
            # Get chunks from document
            chunks = await self.retriever.retrieve_by_document(document_id, top_k=1)
            
            if not chunks:
                return []
            
            # Use first chunk content as query
            query = chunks[0]['content']
            
            # Search for similar
            similar = await self.retriever.retrieve(
                query=query,
                top_k=top_k + 1,  # +1 to account for self
                strategy="vector_only"
            )
            
            # Filter out the source document
            filtered = [
                s for s in similar 
                if s.get('metadata', {}).get('document_id') != document_id
            ]
            
            return filtered[:top_k]
            
        except Exception as e:
            logger.error(f"Error finding similar documents: {e}")
            return []
    
    async def batch_query(
        self,
        queries: List[str],
        user_permissions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch
        
        Args:
            queries: List of queries
            user_permissions: User access filters
            
        Returns:
            List of responses
        """
        results = []
        
        for query in queries:
            result = await self.query(
                query_text=query,
                user_permissions=user_permissions
            )
            results.append(result)
        
        return results
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        try:
            retriever_stats = await self.retriever.get_stats() if hasattr(self.retriever, 'get_stats') else {}
            
            return {
                "llm": {
                    "provider": self.llm.get_provider_name(),
                    "model": self.llm.model_name,
                    "temperature": self.llm.temperature
                },
                "retriever": retriever_stats
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}