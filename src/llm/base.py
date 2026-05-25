# /src/llm/base.py
"""
LLM interface abstraction for model-agnostic answer generation
Implements FR-16, FR-17: Model agnosticism and switching
Implements FR-13, FR-14, FR-15: Context-constrained generation with citations
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from enum import Enum


class LLMProvider(Enum):
    """Supported LLM providers"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LOCAL = "local"


@dataclass
class Citation:
    """Source citation for generated answer"""
    source_id: str
    source_title: str
    source_system: str
    relevance_score: float
    excerpt: str  # Relevant excerpt from source
    chunk_id: str


@dataclass
class GeneratedAnswer:
    """
    Complete answer with sources
    Implements FR-14: Source attribution
    Implements FR-15: Uncertainty handling
    """
    query: str
    answer: str
    citations: List[Citation]
    confidence: float  # 0.0 to 1.0
    has_sufficient_context: bool
    reasoning: Optional[str] = None  # Chain of thought if enabled
    tokens_used: int = 0
    
    @property
    def is_reliable(self) -> bool:
        """Check if answer has sufficient backing"""
        return self.has_sufficient_context and self.confidence > 0.5


class BaseLLM(ABC):
    """
    Abstract base class for all LLM implementations
    Ensures consistent interface across providers
    """
    
    def __init__(
        self,
        model_name: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
        **kwargs
    ):
        """
        Initialize LLM client
        
        Args:
            model_name: Model identifier
            temperature: Sampling temperature
            max_tokens: Maximum response tokens
            **kwargs: Provider-specific parameters
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.config = kwargs
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Generate text completion
        
        Args:
            prompt: User prompt
            system_prompt: System instruction
            **kwargs: Additional parameters
            
        Returns:
            Generated text
        """
        pass
    
    @abstractmethod
    async def count_tokens(self, text: str) -> int:
        """
        Count tokens in text
        
        Args:
            text: Text to count
            
        Returns:
            Token count
        """
        pass
    
    @abstractmethod
    async def validate_connection(self) -> bool:
        """
        Test API connection
        
        Returns:
            True if connection valid
        """
        pass
    
    def get_provider_name(self) -> str:
        """Get provider name"""
        return self.__class__.__name__


class AnswerGenerator:
    """
    Orchestrates answer generation with retrieval
    Implements FR-13: Context-constrained generation
    """
    
    SYSTEM_PROMPT = """You are a knowledge assistant for an organization. Your role is to answer questions based ONLY on the provided context documents.

CRITICAL RULES:
1. Only use information from the provided context
2. If the context doesn't contain enough information, explicitly say so
3. Cite specific sources for every claim
4. Never make assumptions or use external knowledge
5. If uncertain, express your uncertainty clearly

Format your response as:
- Direct answer to the question
- Relevant details with source citations [Source: document_name]
- Confidence level in your answer"""
    
    INSUFFICIENT_DATA_RESPONSE = "I don't have sufficient information in the available documents to answer this question accurately. The retrieved context does not contain relevant details about {topic}."
    
    def __init__(self, llm: BaseLLM):
        """
        Initialize generator
        
        Args:
            llm: LLM implementation to use
        """
        self.llm = llm
    
    async def generate_answer(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        min_chunks: int = 2
    ) -> GeneratedAnswer:
        """
        Generate answer from retrieved context
        
        Args:
            query: User query
            retrieved_chunks: Retrieved document chunks with metadata
            min_chunks: Minimum chunks required for answer
            
        Returns:
            GeneratedAnswer with citations
        """
        # Check if we have enough context (FR-15)
        if len(retrieved_chunks) < min_chunks:
            return GeneratedAnswer(
                query=query,
                answer=self.INSUFFICIENT_DATA_RESPONSE.format(
                    topic=self._extract_topic(query)
                ),
                citations=[],
                confidence=0.0,
                has_sufficient_context=False,
                tokens_used=0
            )
        
        # Build context from chunks
        context = self._build_context(retrieved_chunks)
        
        # Check token limit
        context_tokens = await self.llm.count_tokens(context)
        if context_tokens > self.llm.max_tokens * 0.7:  # Reserve 30% for response
            # Truncate context
            context = self._truncate_context(context, int(self.llm.max_tokens * 0.7))
        
        # Build prompt (FR-13: Context-constrained)
        prompt = self._build_prompt(query, context)
        
        # Generate answer
        try:
            answer_text = await self.llm.generate(
                prompt=prompt,
                system_prompt=self.SYSTEM_PROMPT
            )
            
            # Parse citations from answer (FR-14)
            citations = self._extract_citations(answer_text, retrieved_chunks)
            
            # Assess confidence
            confidence = self._assess_confidence(answer_text, citations)
            
            return GeneratedAnswer(
                query=query,
                answer=answer_text,
                citations=citations,
                confidence=confidence,
                has_sufficient_context=True,
                tokens_used=context_tokens + await self.llm.count_tokens(answer_text)
            )
            
        except Exception as e:
            # Graceful degradation (NFR 4.3)
            return GeneratedAnswer(
                query=query,
                answer=f"Error generating answer: {str(e)}",
                citations=[],
                confidence=0.0,
                has_sufficient_context=False,
                tokens_used=0
            )
    
    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Build formatted context from chunks"""
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Document {i}: {chunk.get('title', 'Unknown')}]\n"
                f"Source: {chunk.get('source_system', 'Unknown')}\n"
                f"Content: {chunk['content']}\n"
            )
        
        return "\n\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build complete prompt with query and context"""
        return f"""Context Documents:
{context}

Question: {query}

Provide a detailed answer based ONLY on the context above. Include source citations."""
    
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
        
        # Simple citation extraction (can be enhanced)
        for chunk in chunks:
            # Check if chunk is referenced in answer
            if chunk.get('title', '') in answer or chunk.get('source_id', '') in answer:
                citations.append(Citation(
                    source_id=chunk.get('source_id', ''),
                    source_title=chunk.get('title', 'Unknown'),
                    source_system=chunk.get('source_system', 'Unknown'),
                    relevance_score=chunk.get('score', 0.0),
                    excerpt=chunk['content'][:200] + "...",
                    chunk_id=chunk.get('chunk_id', '')
                ))
        
        return citations
    
    def _assess_confidence(self, answer: str, citations: List[Citation]) -> float:
        """Assess confidence in generated answer"""
        # Simple heuristic
        confidence = 0.5
        
        # Boost if citations present
        if citations:
            confidence += 0.3 * min(len(citations) / 3, 1.0)
        
        # Reduce if uncertainty language detected
        uncertainty_phrases = [
            "not sure", "unclear", "might be", "possibly",
            "don't have enough", "insufficient"
        ]
        if any(phrase in answer.lower() for phrase in uncertainty_phrases):
            confidence -= 0.3
        
        return max(0.0, min(1.0, confidence))
    
    def _extract_topic(self, query: str) -> str:
        """Extract main topic from query"""
        # Simple topic extraction
        words = query.lower().split()
        # Remove common question words
        stopwords = {'what', 'when', 'where', 'who', 'why', 'how', 'is', 'are', 'the', 'a'}
        topic_words = [w for w in words if w not in stopwords]
        return " ".join(topic_words[:3]) if topic_words else "this topic"
    
    def _truncate_context(self, context: str, max_tokens: int) -> str:
        """Truncate context to fit token limit"""
        # Simple truncation (can be enhanced with smarter selection)
        sentences = context.split('. ')
        truncated = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            if current_length + sentence_length > max_tokens:
                break
            truncated.append(sentence)
            current_length += sentence_length
        
        return '. '.join(truncated)