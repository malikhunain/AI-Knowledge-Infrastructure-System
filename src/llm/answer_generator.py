# /src/ll/answer_generator.py
"""
Answer generation with source attribution
Implements FR-13, FR-14, FR-15: Context-constrained generation with citations
"""
from typing import List, Dict, Any, Optional
import re
import logging
from dataclasses import dataclass

from src.llm.base import BaseLLM, GeneratedAnswer, Citation
from src.llm.clients import LLMFactory

logger = logging.getLogger(__name__)


@dataclass
class RetrievalContext:
    """Context from retrieval for answer generation"""
    chunks: List[Dict[str, Any]]
    query: str
    total_chunks_available: int
    retrieval_time_ms: int


class AnswerGenerator:
    """
    Generates answers with source attribution
    Implements FR-13, FR-14, FR-15: Context-constrained generation
    """
    
    # System prompt for context-constrained generation
    SYSTEM_PROMPT = """You are a knowledgeable assistant for an organization's internal knowledge base. Your role is to answer questions based ONLY on the provided context documents.

CRITICAL RULES:
1. **Only use information from the provided context** - Never use external knowledge
2. **Cite sources for every claim** - Use [Source: document_name] format
3. **Explicit uncertainty** - If context is insufficient, say "I don't have enough information"
4. **No assumptions** - Don't infer or extrapolate beyond what's stated
5. **Preserve accuracy** - Quote exact phrases when precision matters

RESPONSE FORMAT:
- Start with a direct answer to the question
- Provide supporting details with citations
- Note any limitations or caveats
- End with confidence level if uncertain"""
    
    # Response when insufficient context
    INSUFFICIENT_CONTEXT_TEMPLATE = """I don't have sufficient information in the available documents to answer this question accurately.

**What I searched for:** {query}

**What I found:** {chunks_found} relevant passages, but none contained specific information about {missing_info}.

**Suggestion:** Try rephrasing your question or check if this information exists in the knowledge base."""
    
    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        min_chunks_required: int = 2,
        confidence_threshold: float = 0.3
    ):
        """
        Initialize answer generator
        
        Args:
            llm: LLM client (creates default if None)
            min_chunks_required: Minimum chunks needed for answer
            confidence_threshold: Minimum confidence to generate answer
        """
        self.llm = llm or LLMFactory.create_llm()
        self.min_chunks_required = min_chunks_required
        self.confidence_threshold = confidence_threshold
        
        logger.info(f"AnswerGenerator initialized with {self.llm.get_provider_name()}")
    
    async def generate_answer(
        self,
        query: str,
        retrieval_context: RetrievalContext
    ) -> GeneratedAnswer:
        """
        Generate answer from retrieved context
        Implements FR-13, FR-14, FR-15
        
        Args:
            query: User query
            retrieval_context: Retrieved chunks and metadata
            
        Returns:
            GeneratedAnswer with citations and confidence
        """
        chunks = retrieval_context.chunks
        
        # Check if we have sufficient context (FR-15)
        if not self._has_sufficient_context(chunks):
            return self._generate_insufficient_answer(query, chunks)
        
        # Build context from chunks
        context = self._build_context(chunks)
        
        # Check token limits
        context_tokens = await self.llm.count_tokens(context)
        if context_tokens > self.llm.max_tokens * 0.6:
            # Reserve 40% for response
            context = await self._truncate_context(context, int(self.llm.max_tokens * 0.6))
            logger.warning(f"Context truncated to fit token limit")
        
        # Build prompt
        prompt = self._build_prompt(query, context)
        
        # Generate answer
        try:
            import time
            start_time = time.time()
            
            answer_text = await self.llm.generate(
                prompt=prompt,
                system_prompt=self.SYSTEM_PROMPT
            )
            
            generation_time_ms = int((time.time() - start_time) * 1000)
            
            # Extract citations (FR-14)
            citations = self._extract_citations(answer_text, chunks)
            
            # Assess confidence
            confidence = self._assess_confidence(answer_text, citations, chunks)
            
            # Count tokens
            total_tokens = context_tokens + await self.llm.count_tokens(answer_text)
            
            return GeneratedAnswer(
                query=query,
                answer=answer_text,
                citations=citations,
                confidence=confidence,
                has_sufficient_context=True,
                reasoning=None,
                tokens_used=total_tokens
            )
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}", exc_info=True)
            return self._generate_error_answer(query, str(e))
    
    def _has_sufficient_context(self, chunks: List[Dict[str, Any]]) -> bool:
        """
        Check if retrieved context is sufficient
        Implements FR-15: Uncertainty handling
        """
        if len(chunks) < self.min_chunks_required:
            return False
        
        # Check if chunks have minimum relevance scores
        avg_score = sum(c.get('score', 0) for c in chunks) / len(chunks)
        if avg_score < self.confidence_threshold:
            return False
        
        # Check if chunks have actual content
        if not any(len(c.get('content', '').strip()) > 50 for c in chunks):
            return False
        
        return True
    
    def _generate_insufficient_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]]
    ) -> GeneratedAnswer:
        """
        Generate response when context is insufficient
        Implements FR-15: Explicit insufficient data message
        """
        # Extract topic from query
        missing_info = self._extract_topic(query)
        
        answer = self.INSUFFICIENT_CONTEXT_TEMPLATE.format(
            query=query,
            chunks_found=len(chunks),
            missing_info=missing_info
        )
        
        return GeneratedAnswer(
            query=query,
            answer=answer,
            citations=[],
            confidence=0.0,
            has_sufficient_context=False,
            tokens_used=0
        )
    
    def _generate_error_answer(self, query: str, error: str) -> GeneratedAnswer:
        """Generate response when generation fails"""
        return GeneratedAnswer(
            query=query,
            answer=f"I encountered an error while generating the answer: {error}",
            citations=[],
            confidence=0.0,
            has_sufficient_context=False,
            tokens_used=0
        )
    
    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Build formatted context from chunks
        Implements FR-13: Context construction
        """
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.get('metadata', {})
            
            # Format chunk with metadata
            chunk_text = f"""[Document {i}]
Title: {metadata.get('title', 'Unknown')}
Source: {metadata.get('source_system', 'Unknown')}
Author: {metadata.get('author', 'Unknown')}

Content:
{chunk['content']}

---"""
            context_parts.append(chunk_text)
        
        return "\n\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build complete prompt with query and context
        Implements FR-13: Context-constrained prompting
        """
        return f"""## Context Documents

{context}

## Question

{query}

## Instructions

Based ONLY on the context documents above, provide a detailed and accurate answer. Include specific citations using [Source: document_title] format. If the context doesn't contain enough information, explicitly state what's missing."""
    
    def _extract_citations(
        self,
        answer: str,
        chunks: List[Dict[str, Any]]
    ) -> List[Citation]:
        """
        Extract citations from generated answer
        Implements FR-14: Source attribution
        """
        citations = []
        seen_sources = set()
        
        # Look for [Source: ...] patterns in answer
        citation_pattern = r'\[Source:\s*([^\]]+)\]'
        matches = re.finditer(citation_pattern, answer, re.IGNORECASE)
        
        for match in matches:
            source_ref = match.group(1).strip()
            
            # Find matching chunk
            for chunk in chunks:
                metadata = chunk.get('metadata', {})
                title = metadata.get('title', metadata.get('document_id', ''))
                
                # Check if this chunk matches the citation
                if source_ref.lower() in title.lower() or title.lower() in source_ref.lower():
                    if title not in seen_sources:
                        citation = Citation(
                            source_id=metadata.get('document_id', ''),
                            source_title=title,
                            source_system=metadata.get('source_system', 'unknown'),
                            relevance_score=chunk.get('score', 0.0),
                            excerpt=chunk['content'][:200] + "...",
                            chunk_id=chunk.get('chunk_id', '')
                        )
                        citations.append(citation)
                        seen_sources.add(title)
        
        # If no explicit citations found, include top chunks as implicit citations
        if not citations:
            for chunk in chunks[:3]:
                metadata = chunk.get('metadata', {})
                citation = Citation(
                    source_id=metadata.get('document_id', ''),
                    source_title=metadata.get('title', 'Unknown'),
                    source_system=metadata.get('source_system', 'unknown'),
                    relevance_score=chunk.get('score', 0.0),
                    excerpt=chunk['content'][:200] + "...",
                    chunk_id=chunk.get('chunk_id', '')
                )
                citations.append(citation)
        
        return citations
    
    def _assess_confidence(
        self,
        answer: str,
        citations: List[Citation],
        chunks: List[Dict[str, Any]]
    ) -> float:
        """
        Assess confidence in generated answer
        Returns score between 0.0 and 1.0
        """
        confidence = 0.5  # Base confidence
        
        # Boost for citations
        if citations:
            confidence += 0.2 * min(len(citations) / 3, 1.0)
        
        # Boost for high-quality retrieved chunks
        if chunks:
            avg_score = sum(c.get('score', 0) for c in chunks) / len(chunks)
            confidence += 0.2 * avg_score
        
        # Reduce for uncertainty language
        uncertainty_phrases = [
            "not sure", "unclear", "might", "possibly", "perhaps",
            "don't have enough", "insufficient", "cannot determine",
            "not specified", "not mentioned"
        ]
        
        uncertainty_count = sum(
            1 for phrase in uncertainty_phrases 
            if phrase in answer.lower()
        )
        confidence -= 0.1 * min(uncertainty_count, 3)
        
        # Boost for specific details (numbers, dates, names)
        if re.search(r'\b\d{4}\b', answer):  # Years
            confidence += 0.05
        if re.search(r'\b\d+\.\d+\b', answer):  # Numbers
            confidence += 0.05
        
        return max(0.0, min(1.0, confidence))
    
    async def _truncate_context(self, context: str, max_tokens: int) -> str:
        """
        Truncate context to fit token limit while preserving complete documents
        """
        documents = context.split('---')
        
        truncated_docs = []
        current_tokens = 0
        
        for doc in documents:
            doc_tokens = await self.llm.count_tokens(doc)
            
            if current_tokens + doc_tokens <= max_tokens:
                truncated_docs.append(doc)
                current_tokens += doc_tokens
            else:
                break
        
        return '---'.join(truncated_docs)
    
    def _extract_topic(self, query: str) -> str:
        """Extract main topic from query for error messages"""
        # Remove question words
        words = query.lower().split()
        stopwords = {
            'what', 'when', 'where', 'who', 'why', 'how', 'is', 'are',
            'the', 'a', 'an', 'do', 'does', 'can', 'could', 'should'
        }
        
        topic_words = [w for w in words if w not in stopwords]
        return " ".join(topic_words[:5]) if topic_words else "this topic"