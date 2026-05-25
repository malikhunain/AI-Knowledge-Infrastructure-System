# /src/proessing/chunker.py
"""
Content chunking optimized per content type
Implements FR-4: Content chunking with type-specific strategies
"""
from typing import List, Dict, Any
from dataclasses import dataclass
import re
from config.settings import settings
from src.ingestion.base import Document, DocumentType


@dataclass
class Chunk:
    """A chunk of a document with metadata"""
    chunk_id: str
    document_id: str
    content: str
    chunk_index: int
    
    # Inherited from parent document
    source_system: str
    source_id: str
    doc_type: DocumentType
    author: str
    created_at: Any
    modified_at: Any
    access_level: str
    
    # Chunk-specific metadata
    start_char: int
    end_char: int
    metadata: Dict[str, Any]


class DocumentChunker:
    """
    Handles chunking of documents based on their type
    Different strategies for text, code, tables, etc.
    """
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        code_chunk_size: int = None
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.code_chunk_size = code_chunk_size or settings.CODE_CHUNK_SIZE
    
    def chunk_document(self, document: Document) -> List[Chunk]:
        """
        Main entry point for chunking a document
        Routes to appropriate chunking strategy based on document type
        
        Args:
            document: Document to chunk
            
        Returns:
            List of Chunk objects
        """
        if document.doc_type == DocumentType.CODE:
            return self._chunk_code(document)
        elif document.doc_type == DocumentType.MARKDOWN:
            return self._chunk_markdown(document)
        elif document.doc_type in [DocumentType.TEXT, DocumentType.PDF]:
            return self._chunk_text(document)
        else:
            # Default to text chunking
            return self._chunk_text(document)
    
    def _chunk_text(self, document: Document) -> List[Chunk]:
        """
        Chunk plain text with overlap
        Uses sentence boundaries when possible
        """
        text = document.content
        chunks = []
        
        # Split by sentences first
        sentences = self._split_sentences(text)
        
        current_chunk = []
        current_length = 0
        chunk_index = 0
        start_char = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Create chunk
                chunk_content = " ".join(current_chunk)
                end_char = start_char + len(chunk_content)
                
                chunks.append(self._create_chunk(
                    document=document,
                    content=chunk_content,
                    chunk_index=chunk_index,
                    start_char=start_char,
                    end_char=end_char
                ))
                
                chunk_index += 1
                
                # Calculate overlap: keep last few sentences
                overlap_text = chunk_content[-self.chunk_overlap:]
                overlap_sentences = [s for s in current_chunk if s in overlap_text]
                
                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s) for s in current_chunk)
                start_char = end_char - len(" ".join(overlap_sentences))
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # Add remaining chunk
        if current_chunk:
            chunk_content = " ".join(current_chunk)
            chunks.append(self._create_chunk(
                document=document,
                content=chunk_content,
                chunk_index=chunk_index,
                start_char=start_char,
                end_char=start_char + len(chunk_content)
            ))
        
        return chunks
    
    def _chunk_code(self, document: Document) -> List[Chunk]:
        """
        Chunk code by logical units (functions, classes, etc.)
        Larger chunks for code context
        """
        text = document.content
        chunks = []
        
        # Try to split by functions/classes
        code_blocks = self._split_code_blocks(text)
        
        chunk_index = 0
        current_position = 0
        
        for block in code_blocks:
            block_size = len(block)
            
            if block_size <= self.code_chunk_size:
                # Block fits in one chunk
                chunks.append(self._create_chunk(
                    document=document,
                    content=block,
                    chunk_index=chunk_index,
                    start_char=current_position,
                    end_char=current_position + block_size
                ))
                chunk_index += 1
            else:
                # Block too large, split by lines with overlap
                sub_chunks = self._chunk_large_code_block(
                    block, self.code_chunk_size, self.chunk_overlap
                )
                for sub_chunk in sub_chunks:
                    chunks.append(self._create_chunk(
                        document=document,
                        content=sub_chunk,
                        chunk_index=chunk_index,
                        start_char=current_position,
                        end_char=current_position + len(sub_chunk)
                    ))
                    chunk_index += 1
                    current_position += len(sub_chunk)
                continue
            
            current_position += block_size
        
        return chunks
    
    def _chunk_markdown(self, document: Document) -> List[Chunk]:
        """
        Chunk markdown by headers and sections
        Preserves document structure
        """
        text = document.content
        chunks = []
        
        # Split by headers (# ## ### etc.)
        sections = self._split_markdown_sections(text)
        
        chunk_index = 0
        current_position = 0
        
        for section in sections:
            section_size = len(section)
            
            if section_size <= self.chunk_size:
                chunks.append(self._create_chunk(
                    document=document,
                    content=section,
                    chunk_index=chunk_index,
                    start_char=current_position,
                    end_char=current_position + section_size,
                    metadata={"is_section": True}
                ))
                chunk_index += 1
            else:
                # Section too large, split normally
                sub_doc = Document(
                    id=f"{document.id}_section_{chunk_index}",
                    content=section,
                    source_system=document.source_system,
                    source_id=document.source_id,
                    title=document.title,
                    doc_type=DocumentType.TEXT,
                    author=document.author,
                    created_at=document.created_at,
                    modified_at=document.modified_at,
                    access_level=document.access_level
                )
                sub_chunks = self._chunk_text(sub_doc)
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)
            
            current_position += section_size
        
        return chunks
    
    def _create_chunk(
        self,
        document: Document,
        content: str,
        chunk_index: int,
        start_char: int,
        end_char: int,
        metadata: Dict[str, Any] = None
    ) -> Chunk:
        """Helper to create a Chunk object"""
        return Chunk(
            chunk_id=f"{document.id}_chunk_{chunk_index}",
            document_id=document.id,
            content=content,
            chunk_index=chunk_index,
            source_system=document.source_system,
            source_id=document.source_id,
            doc_type=document.doc_type,
            author=document.author,
            created_at=document.created_at,
            modified_at=document.modified_at,
            access_level=document.access_level,
            start_char=start_char,
            end_char=end_char,
            metadata=metadata or {}
        )
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitter (can be enhanced with spaCy)
        sentence_endings = r'[.!?]+[\s]+'
        sentences = re.split(sentence_endings, text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _split_code_blocks(self, code: str) -> List[str]:
        """Split code by functions/classes"""
        # Simple heuristic: split by function/class definitions
        patterns = [
            r'^\s*(def |class |async def )',  # Python
            r'^\s*(function |const .* = |class )',  # JavaScript
        ]
        
        blocks = []
        current_block = []
        
        for line in code.split('\n'):
            is_new_block = any(re.match(p, line) for p in patterns)
            
            if is_new_block and current_block:
                blocks.append('\n'.join(current_block))
                current_block = [line]
            else:
                current_block.append(line)
        
        if current_block:
            blocks.append('\n'.join(current_block))
        
        return blocks if blocks else [code]
    
    def _chunk_large_code_block(
        self, code: str, max_size: int, overlap: int
    ) -> List[str]:
        """Split large code block by lines with overlap"""
        lines = code.split('\n')
        chunks = []
        current_chunk = []
        current_size = 0
        
        for line in lines:
            line_size = len(line) + 1  # +1 for newline
            
            if current_size + line_size > max_size and current_chunk:
                chunks.append('\n'.join(current_chunk))
                # Keep last few lines for overlap
                overlap_lines = int(overlap / 50)  # Approximate lines
                current_chunk = current_chunk[-overlap_lines:] if overlap_lines else []
                current_size = sum(len(l) + 1 for l in current_chunk)
            
            current_chunk.append(line)
            current_size += line_size
        
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        return chunks
    
    def _split_markdown_sections(self, markdown: str) -> List[str]:
        """Split markdown by headers"""
        sections = []
        current_section = []
        
        for line in markdown.split('\n'):
            if line.startswith('#') and current_section:
                sections.append('\n'.join(current_section))
                current_section = [line]
            else:
                current_section.append(line)
        
        if current_section:
            sections.append('\n'.join(current_section))
        
        return sections if sections else [markdown]