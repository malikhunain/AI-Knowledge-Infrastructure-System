# /src/ingestion/pdf.py
"""
PDF file processor
Implements FR-1: Source connectivity for PDF files
"""
from typing import List, Dict, Any
from datetime import datetime
from pathlib import Path
import hashlib
import logging
import PyPDF2
from pypdf import PdfReader

from src.ingestion.base import BaseDataSource, Document, DocumentType

logger = logging.getLogger(__name__)


class PDFDataSource(BaseDataSource):
    """
    PDF file processor for AKIS
    Supports local PDF files and directories
    """
    
    def __init__(self, source_id: str, config: Dict[str, Any]):
        """
        Initialize PDF processor
        
        Config keys:
            - path: Path to PDF file or directory
            - recursive: If True and path is directory, process subdirectories
            - patterns: Optional list of filename patterns to match (e.g., ["*.pdf"])
        """
        super().__init__(source_id, config)
        self.path = Path(config.get("path", "."))
        self.recursive = config.get("recursive", False)
        self.patterns = config.get("patterns", ["*.pdf"])
        self._file_cache = {}  # Track files and their modification times
    
    async def connect(self) -> bool:
        """Validate PDF path exists"""
        try:
            if not self.path.exists():
                logger.error(f"Path does not exist: {self.path}")
                return False
            
            logger.info(f"Connected to PDF source at {self.path}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to PDF source: {e}")
            return False
    
    async def disconnect(self):
        """Nothing to disconnect for local files"""
        pass
    
    async def validate_credentials(self) -> bool:
        """Validate path is readable"""
        try:
            return self.path.exists() and (self.path.is_file() or self.path.is_dir())
        except Exception as e:
            logger.error(f"PDF path validation failed: {e}")
            return False
    
    async def fetch_all(self) -> List[Document]:
        """
        Fetch all PDF files
        Implements FR-1: Full sync
        """
        documents = []
        
        try:
            pdf_files = self._get_pdf_files()
            
            for pdf_path in pdf_files:
                doc = await self._process_pdf(pdf_path)
                if doc:
                    documents.append(doc)
                    # Update cache
                    self._file_cache[str(pdf_path)] = pdf_path.stat().st_mtime
            
            logger.info(f"Processed {len(documents)} PDF files")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching PDF files: {e}")
            return documents
    
    async def fetch_updated(self, since: datetime) -> List[Document]:
        """
        Fetch PDFs modified since given timestamp
        Implements FR-2: Incremental sync
        """
        documents = []
        since_timestamp = since.timestamp()
        
        try:
            pdf_files = self._get_pdf_files()
            
            for pdf_path in pdf_files:
                file_mtime = pdf_path.stat().st_mtime
                
                # Check if file is new or modified
                cached_mtime = self._file_cache.get(str(pdf_path))
                
                if cached_mtime is None or file_mtime > cached_mtime:
                    if file_mtime > since_timestamp:
                        doc = await self._process_pdf(pdf_path)
                        if doc:
                            documents.append(doc)
                            self._file_cache[str(pdf_path)] = file_mtime
            
            logger.info(f"Processed {len(documents)} updated PDF files since {since}")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching updated PDFs: {e}")
            return documents
    
    async def fetch_deleted(self, since: datetime) -> List[str]:
        """
        Detect deleted PDF files
        Compares cache with current filesystem
        """
        deleted_ids = []
        
        try:
            current_files = {str(f) for f in self._get_pdf_files()}
            cached_files = set(self._file_cache.keys())
            
            # Files in cache but not on disk are deleted
            deleted_files = cached_files - current_files
            
            for file_path in deleted_files:
                # Generate document ID for deleted file
                doc_id = f"pdf_{hashlib.md5(file_path.encode()).hexdigest()}"
                deleted_ids.append(doc_id)
                # Remove from cache
                del self._file_cache[file_path]
            
            if deleted_ids:
                logger.info(f"Detected {len(deleted_ids)} deleted PDF files")
            
            return deleted_ids
            
        except Exception as e:
            logger.error(f"Error detecting deleted PDFs: {e}")
            return deleted_ids
    
    def _get_pdf_files(self) -> List[Path]:
        """Get list of PDF files based on configuration"""
        pdf_files = []
        
        if self.path.is_file():
            # Single file
            if self.path.suffix.lower() == '.pdf':
                pdf_files.append(self.path)
        else:
            # Directory
            for pattern in self.patterns:
                if self.recursive:
                    pdf_files.extend(self.path.rglob(pattern))
                else:
                    pdf_files.extend(self.path.glob(pattern))
        
        return pdf_files
    
    async def _process_pdf(self, pdf_path: Path) -> Document:
        """Process a single PDF file and extract content"""
        try:
            # Read PDF
            with open(pdf_path, 'rb') as file:
                reader = PdfReader(file)
                
                # Extract metadata
                metadata = reader.metadata or {}
                title = metadata.get('/Title') or pdf_path.stem
                author = metadata.get('/Author') or metadata.get('/Creator')
                
                # Extract text from all pages
                text_parts = []
                for page_num, page in enumerate(reader.pages, 1):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            text_parts.append(f"[Page {page_num}]\n{text}")
                    except Exception as e:
                        logger.warning(f"Error extracting page {page_num} from {pdf_path}: {e}")
                        continue
                
                content = "\n\n".join(text_parts)
                
                if not content.strip():
                    logger.warning(f"No text extracted from {pdf_path}")
                    return None
                
                # Get file stats
                stats = pdf_path.stat()
                created_time = datetime.fromtimestamp(stats.st_ctime)
                modified_time = datetime.fromtimestamp(stats.st_mtime)
                
                # Calculate checksum
                checksum = self._calculate_file_checksum(pdf_path)
                
                # Generate document ID
                doc_id = f"pdf_{hashlib.md5(str(pdf_path).encode()).hexdigest()}"
                
                return Document(
                    id=doc_id,
                    content=content,
                    source_system="pdf",
                    source_id=str(pdf_path),
                    title=title,
                    doc_type=DocumentType.PDF,
                    author=author,
                    created_at=created_time,
                    modified_at=modified_time,
                    access_level="internal",
                    url=f"file://{pdf_path.absolute()}",
                    checksum=checksum,
                    metadata={
                        "file_path": str(pdf_path),
                        "file_size": stats.st_size,
                        "page_count": len(reader.pages),
                        "pdf_metadata": {
                            k.replace('/', ''): str(v) 
                            for k, v in metadata.items() 
                            if k and v
                        }
                    }
                )
                
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            return None
    
    def _calculate_file_checksum(self, file_path: Path) -> str:
        """Calculate MD5 checksum of file"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()