# /src/ingestion/base.py
"""
Base ingestion interface for all data sources
Implements FR-1, FR-2, FR-3: Source connectivity, incremental sync, scheduling
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum


class DocumentType(Enum):
    """Document types for different processing strategies"""
    TEXT = "text"
    CODE = "code"
    PDF = "pdf"
    MARKDOWN = "markdown"
    HTML = "html"


@dataclass
class Document:
    """
    Standard document structure across all sources
    Implements FR-5: Metadata enrichment
    """
    id: str
    content: str
    source_system: str
    source_id: str
    title: str
    doc_type: DocumentType
    
    # Metadata (FR-5)
    author: Optional[str] = None
    created_at: Optional[datetime] = None
    modified_at: Optional[datetime] = None
    access_level: str = "internal"  # For FR-12, FR-18
    tags: List[str] = None
    url: Optional[str] = None
    
    # Versioning (FR-6)
    version: int = 1
    checksum: Optional[str] = None
    
    # Additional metadata
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.metadata is None:
            self.metadata = {}


@dataclass
class SyncResult:
    """Result of a sync operation"""
    source_name: str
    documents_fetched: int
    documents_new: int
    documents_updated: int
    documents_deleted: int
    errors: List[str]
    sync_started_at: datetime
    sync_completed_at: datetime
    
    @property
    def success(self) -> bool:
        return len(self.errors) == 0


class BaseDataSource(ABC):
    """
    Abstract base class for all data source connectors
    Ensures consistent interface across different sources
    """
    
    def __init__(self, source_id: str, config: Dict[str, Any]):
        """
        Initialize data source
        
        Args:
            source_id: Unique identifier for this source instance
            config: Source-specific configuration
        """
        self.source_id = source_id
        self.config = config
        self.last_sync: Optional[datetime] = None
    
    @abstractmethod
    async def connect(self) -> bool:
        """
        Establish connection to data source
        
        Returns:
            True if connection successful
        """
        pass
    
    @abstractmethod
    async def disconnect(self):
        """Close connection and cleanup resources"""
        pass
    
    @abstractmethod
    async def fetch_all(self) -> List[Document]:
        """
        Fetch all documents from source (initial sync)
        
        Returns:
            List of Document objects
        """
        pass
    
    @abstractmethod
    async def fetch_updated(self, since: datetime) -> List[Document]:
        """
        Fetch only documents modified since given timestamp
        Implements FR-2: Incremental sync
        
        Args:
            since: Fetch documents modified after this time
            
        Returns:
            List of modified/new Document objects
        """
        pass
    
    @abstractmethod
    async def fetch_deleted(self, since: datetime) -> List[str]:
        """
        Get IDs of documents deleted since given timestamp
        
        Args:
            since: Check deletions after this time
            
        Returns:
            List of deleted document IDs
        """
        pass
    
    @abstractmethod
    async def validate_credentials(self) -> bool:
        """
        Validate that credentials/configuration are correct
        
        Returns:
            True if credentials valid
        """
        pass
    
    async def sync(self, incremental: bool = True) -> SyncResult:
        """
        Perform sync operation
        Implements FR-2: Incremental sync with fallback to full sync
        
        Args:
            incremental: If True and last_sync exists, do incremental sync
            
        Returns:
            SyncResult with statistics
        """
        sync_started = datetime.utcnow()
        errors = []
        
        try:
            # Connect to source
            connected = await self.connect()
            if not connected:
                errors.append("Failed to connect to data source")
                return SyncResult(
                    source_name=self.source_id,
                    documents_fetched=0,
                    documents_new=0,
                    documents_updated=0,
                    documents_deleted=0,
                    errors=errors,
                    sync_started_at=sync_started,
                    sync_completed_at=datetime.utcnow()
                )
            
            # Determine sync type
            if incremental and self.last_sync:
                documents = await self.fetch_updated(self.last_sync)
                deleted_ids = await self.fetch_deleted(self.last_sync)
            else:
                documents = await self.fetch_all()
                deleted_ids = []
            
            # Close connection
            await self.disconnect()
            
            # Update last sync time
            self.last_sync = sync_started
            
            return SyncResult(
                source_name=self.source_id,
                documents_fetched=len(documents),
                documents_new=len([d for d in documents if d.version == 1]),
                documents_updated=len([d for d in documents if d.version > 1]),
                documents_deleted=len(deleted_ids),
                errors=errors,
                sync_started_at=sync_started,
                sync_completed_at=datetime.utcnow()
            )
            
        except Exception as e:
            errors.append(f"Sync failed: {str(e)}")
            return SyncResult(
                source_name=self.source_id,
                documents_fetched=0,
                documents_new=0,
                documents_updated=0,
                documents_deleted=0,
                errors=errors,
                sync_started_at=sync_started,
                sync_completed_at=datetime.utcnow()
            )
    
    def get_source_name(self) -> str:
        """Get human-readable source name"""
        return self.__class__.__name__