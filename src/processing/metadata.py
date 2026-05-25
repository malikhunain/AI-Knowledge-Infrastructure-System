# /src/processing/metadata.py
"""
Metadata enrichment and extraction
Implements FR-5: Metadata enrichment
"""
from typing import Dict, Any, List, Optional
from datetime import datetime
import re
import hashlib
import logging
from collections import Counter

from src.ingestion.base import Document, DocumentType

logger = logging.getLogger(__name__)


class MetadataEnricher:
    """
    Enriches document metadata with extracted information
    Implements FR-5: Metadata enrichment
    """
    
    # Common programming languages for code detection
    CODE_EXTENSIONS = {
        'py': 'python', 'js': 'javascript', 'ts': 'typescript',
        'java': 'java', 'cpp': 'cpp', 'c': 'c', 'h': 'cpp',
        'cs': 'csharp', 'go': 'go', 'rb': 'ruby', 'php': 'php',
        'swift': 'swift', 'kt': 'kotlin', 'rs': 'rust', 'scala': 'scala'
    }
    
    def __init__(self):
        self.stop_words = self._load_stop_words()
    
    def enrich_document(self, document: Document) -> Document:
        """
        Enrich document with additional metadata
        
        Args:
            document: Document to enrich
            
        Returns:
            Document with enriched metadata
        """
        try:
            # Extract language if code
            if document.doc_type == DocumentType.CODE:
                language = self._detect_language(document)
                document.metadata['language'] = language
            
            # Extract keywords
            keywords = self._extract_keywords(document.content)
            document.metadata['keywords'] = keywords
            
            # Calculate statistics
            stats = self._calculate_statistics(document.content)
            document.metadata['statistics'] = stats
            
            # Extract entities (simple implementation)
            entities = self._extract_entities(document.content)
            document.metadata['entities'] = entities
            
            # Detect document quality indicators
            quality = self._assess_quality(document)
            document.metadata['quality_score'] = quality
            
            # Add enrichment timestamp
            document.metadata['enriched_at'] = datetime.utcnow().isoformat()
            
            logger.debug(f"Enriched document {document.id}")
            return document
            
        except Exception as e:
            logger.error(f"Error enriching document {document.id}: {e}")
            return document
    
    def _detect_language(self, document: Document) -> Optional[str]:
        """Detect programming language from document"""
        # Check file extension in source_id or title
        for ext, lang in self.CODE_EXTENSIONS.items():
            if document.source_id.endswith(f'.{ext}') or document.title.endswith(f'.{ext}'):
                return lang
        
        # Try to detect from content patterns
        content_lower = document.content.lower()
        
        if 'def ' in content_lower and 'import ' in content_lower:
            return 'python'
        elif 'function ' in content_lower and ('const ' in content_lower or 'let ' in content_lower):
            return 'javascript'
        elif 'public class' in document.content or 'private class' in document.content:
            return 'java'
        
        return None
    
    def _extract_keywords(self, content: str, max_keywords: int = 20) -> List[str]:
        """
        Extract important keywords from content
        Simple TF-based extraction
        """
        # Clean and tokenize
        words = re.findall(r'\b[a-z]{3,}\b', content.lower())
        
        # Remove stop words
        words = [w for w in words if w not in self.stop_words]
        
        # Count frequencies
        word_freq = Counter(words)
        
        # Get top keywords
        keywords = [word for word, count in word_freq.most_common(max_keywords)]
        
        return keywords
    
    def _calculate_statistics(self, content: str) -> Dict[str, Any]:
        """Calculate content statistics"""
        # Clean content
        text = content.strip()
        
        # Count various elements
        stats = {
            'char_count': len(text),
            'word_count': len(text.split()),
            'line_count': len(text.split('\n')),
            'paragraph_count': len([p for p in text.split('\n\n') if p.strip()]),
            'sentence_count': len(re.findall(r'[.!?]+', text)),
        }
        
        # Calculate average sentence length
        if stats['sentence_count'] > 0:
            stats['avg_sentence_length'] = stats['word_count'] / stats['sentence_count']
        else:
            stats['avg_sentence_length'] = 0
        
        # Detect special elements
        stats['has_code_blocks'] = '```' in text or '    ' in text
        stats['has_links'] = bool(re.search(r'https?://', text))
        stats['has_lists'] = bool(re.search(r'^\s*[-*•]\s', text, re.MULTILINE))
        
        return stats
    
    def _extract_entities(self, content: str) -> Dict[str, List[str]]:
        """
        Extract named entities (simple pattern-based)
        For production, use spaCy or similar
        """
        entities = {
            'emails': [],
            'urls': [],
            'dates': [],
            'mentions': []
        }
        
        # Extract emails
        emails = re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', content)
        entities['emails'] = list(set(emails))[:10]  # Limit to 10
        
        # Extract URLs
        urls = re.findall(r'https?://[^\s<>"{}|\\^`\[\]]+', content)
        entities['urls'] = list(set(urls))[:10]
        
        # Extract dates (simple patterns)
        dates = re.findall(r'\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b', content)
        entities['dates'] = list(set(dates))[:10]
        
        # Extract @mentions
        mentions = re.findall(r'@[a-zA-Z0-9_]+', content)
        entities['mentions'] = list(set(mentions))[:10]
        
        return entities
    
    def _assess_quality(self, document: Document) -> float:
        """
        Assess document quality (0.0 to 1.0)
        Based on completeness and structure
        """
        score = 0.5  # Base score
        
        # Has title
        if document.title and len(document.title) > 5:
            score += 0.1
        
        # Has author
        if document.author:
            score += 0.05
        
        # Has reasonable content length
        content_length = len(document.content)
        if 100 < content_length < 50000:
            score += 0.1
        elif content_length >= 50000:
            score += 0.05
        
        # Has structure (paragraphs, headings)
        if '\n\n' in document.content:
            score += 0.05
        
        if re.search(r'^#+\s', document.content, re.MULTILINE):  # Markdown headings
            score += 0.1
        
        # Has metadata
        if document.metadata and len(document.metadata) > 2:
            score += 0.1
        
        # Not too many repeated lines (spam indicator)
        lines = document.content.split('\n')
        unique_lines = len(set(lines))
        if len(lines) > 0:
            uniqueness = unique_lines / len(lines)
            if uniqueness > 0.7:
                score += 0.1
        
        return min(1.0, score)
    
    def _load_stop_words(self) -> set:
        """Load common stop words"""
        return {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
            'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these',
            'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which',
            'who', 'when', 'where', 'why', 'how', 'all', 'each', 'every', 'some',
            'any', 'few', 'more', 'most', 'other', 'into', 'through', 'during',
            'before', 'after', 'above', 'below', 'between', 'under', 'again',
            'further', 'then', 'once'
        }


class ContentCleaner:
    """
    Cleans and normalizes document content
    """
    
    def clean_document(self, document: Document) -> Document:
        """
        Clean document content
        
        Args:
            document: Document to clean
            
        Returns:
            Document with cleaned content
        """
        try:
            cleaned_content = self._clean_text(document.content)
            document.content = cleaned_content
            
            logger.debug(f"Cleaned document {document.id}")
            return document
            
        except Exception as e:
            logger.error(f"Error cleaning document {document.id}: {e}")
            return document
    
    def _clean_text(self, text: str) -> str:
        """Clean text content"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        
        # Normalize line breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove trailing whitespace from lines
        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        
        # Remove excessive punctuation
        text = re.sub(r'([.!?]){3,}', r'\1\1', text)
        
        return text.strip()


class DocumentHasher:
    """
    Generate checksums and hashes for documents
    Implements FR-6: Versioning support
    """
    
    @staticmethod
    def calculate_content_hash(content: str) -> str:
        """
        Calculate MD5 hash of content
        Used for change detection
        """
        return hashlib.md5(content.encode('utf-8')).hexdigest()
    
    @staticmethod
    def calculate_checksum(document: Document) -> str:
        """
        Calculate checksum including metadata
        More comprehensive than content hash
        """
        # Combine important fields
        checksum_data = f"{document.content}|{document.title}|{document.author}"
        return hashlib.sha256(checksum_data.encode('utf-8')).hexdigest()
    
    @staticmethod
    def has_content_changed(doc1: Document, doc2: Document) -> bool:
        """
        Check if document content has changed
        
        Args:
            doc1: Original document
            doc2: New version of document
            
        Returns:
            True if content changed
        """
        return doc1.checksum != doc2.checksum