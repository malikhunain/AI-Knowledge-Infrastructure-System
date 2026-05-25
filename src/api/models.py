# /src/api/models.py
"""
Database models for AKIS
Implements data persistence for all entities
"""
from sqlalchemy import Column, String, DateTime, Integer, JSON, Text, Float, Boolean, ForeignKey, Enum as SQLEnum
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime
import enum

Base = declarative_base()


class UserRole(str, enum.Enum):
    """User roles for RBAC (FR-18)"""
    ADMIN = "admin"
    USER = "user"
    AUDITOR = "auditor"


class DocumentType(str, enum.Enum):
    """Document types"""
    TEXT = "text"
    CODE = "code"
    PDF = "pdf"
    MARKDOWN = "markdown"
    HTML = "html"


class SourceType(str, enum.Enum):
    """Data source types (FR-1)"""
    NOTION = "notion"
    GOOGLE_DRIVE = "google_drive"
    GITHUB = "github"
    PDF = "pdf"
    LOCAL_FILE = "local_file"


class User(Base):
    """
    User model
    Implements FR-18: RBAC
    """
    __tablename__ = "users"
    
    id = Column(String, primary_key=True)
    email = Column(String, unique=True, nullable=False, index=True)
    username = Column(String, unique=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    
    # Role and permissions
    role = Column(SQLEnum(UserRole), default=UserRole.USER, nullable=False)
    is_active = Column(Boolean, default=True)
    access_level = Column(String, default="internal")  # For document filtering
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_login = Column(DateTime, nullable=True)
    
    # Relationships
    queries = relationship("Query", back_populates="user")
    audit_logs = relationship("AuditLog", back_populates="user")
    
    def __repr__(self):
        return f"<User {self.username} ({self.role})>"


class DataSource(Base):
    """
    Data source configuration
    Implements FR-1: Source connectivity, FR-3: Scheduling
    """
    __tablename__ = "data_sources"
    
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    source_type = Column(SQLEnum(SourceType), nullable=False)
    
    # Configuration (encrypted credentials stored here)
    config = Column(JSON, nullable=False)  # API keys, paths, etc.
    
    # Sync settings (FR-3)
    sync_enabled = Column(Boolean, default=True)
    sync_schedule = Column(String, nullable=True)  # Cron expression
    last_sync_at = Column(DateTime, nullable=True)
    next_sync_at = Column(DateTime, nullable=True)
    
    # Status
    is_active = Column(Boolean, default=True)
    status = Column(String, default="pending")  # pending, syncing, success, error
    last_error = Column(Text, nullable=True)
    
    # Statistics
    total_documents = Column(Integer, default=0)
    total_chunks = Column(Integer, default=0)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    created_by = Column(String, ForeignKey("users.id"))
    
    # Relationships
    documents = relationship("Document", back_populates="data_source", cascade="all, delete-orphan")
    sync_logs = relationship("SyncLog", back_populates="data_source", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<DataSource {self.name} ({self.source_type})>"


class Document(Base):
    """
    Document metadata storage
    Implements FR-5: Metadata enrichment, FR-6: Versioning
    """
    __tablename__ = "documents"
    
    id = Column(String, primary_key=True)
    
    # Source information
    data_source_id = Column(String, ForeignKey("data_sources.id"), nullable=False)
    source_id = Column(String, nullable=False)  # ID in source system
    source_url = Column(String, nullable=True)
    
    # Content metadata
    title = Column(String, nullable=False)
    doc_type = Column(SQLEnum(DocumentType), nullable=False)
    content_hash = Column(String, nullable=True)  # For change detection
    
    # Author and dates (FR-5)
    author = Column(String, nullable=True)
    created_at_source = Column(DateTime, nullable=True)
    modified_at_source = Column(DateTime, nullable=True)
    
    # Access control (FR-12, FR-18)
    access_level = Column(String, default="internal")
    tags = Column(JSON, default=list)
    
    # Versioning (FR-6)
    version = Column(Integer, default=1)
    checksum = Column(String, nullable=True)
    parent_version_id = Column(String, ForeignKey("documents.id"), nullable=True)
    
    # Processing status
    processing_status = Column(String, default="pending")  # pending, processing, indexed, error
    chunk_count = Column(Integer, default=0)
    
    # Additional metadata
    metadata = Column(JSON, default=dict)
    
    # System timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    indexed_at = Column(DateTime, nullable=True)
    
    # Relationships
    data_source = relationship("DataSource", back_populates="documents")
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Document {self.title} v{self.version}>"


class Chunk(Base):
    """
    Document chunk storage
    Implements FR-4: Content chunking
    """
    __tablename__ = "chunks"
    
    id = Column(String, primary_key=True)  # chunk_id
    document_id = Column(String, ForeignKey("documents.id"), nullable=False)
    
    # Chunk content and position
    content = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    start_char = Column(Integer, nullable=False)
    end_char = Column(Integer, nullable=False)
    
    # Embedding reference (stored in vector DB)
    embedding_id = Column(String, nullable=True)
    has_embedding = Column(Boolean, default=False)
    
    # Inherited metadata for quick filtering
    source_system = Column(String, nullable=False)
    doc_type = Column(SQLEnum(DocumentType), nullable=False)
    access_level = Column(String, default="internal")
    
    # Chunk-specific metadata
    metadata = Column(JSON, default=dict)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    indexed_at = Column(DateTime, nullable=True)
    
    # Relationships
    document = relationship("Document", back_populates="chunks")
    
    def __repr__(self):
        return f"<Chunk {self.id} idx={self.chunk_index}>"


class Query(Base):
    """
    Query history and analytics
    Implements FR-20: Audit logging
    """
    __tablename__ = "queries"
    
    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    
    # Query details
    query_text = Column(Text, nullable=False)
    query_vector = Column(JSON, nullable=True)  # For analysis
    
    # Results
    answer = Column(Text, nullable=True)
    confidence = Column(Float, nullable=True)
    has_sufficient_context = Column(Boolean, default=False)
    
    # Retrieved chunks
    retrieved_chunk_ids = Column(JSON, default=list)
    citation_count = Column(Integer, default=0)
    
    # Performance metrics
    retrieval_time_ms = Column(Integer, nullable=True)
    generation_time_ms = Column(Integer, nullable=True)
    total_time_ms = Column(Integer, nullable=True)
    tokens_used = Column(Integer, nullable=True)
    
    # Feedback (future enhancement)
    user_feedback = Column(String, nullable=True)  # positive, negative, neutral
    feedback_comment = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = relationship("User", back_populates="queries")
    
    def __repr__(self):
        return f"<Query {self.id} by {self.user_id}>"


class SyncLog(Base):
    """
    Sync operation logs
    Implements FR-2: Incremental sync tracking
    """
    __tablename__ = "sync_logs"
    
    id = Column(String, primary_key=True)
    data_source_id = Column(String, ForeignKey("data_sources.id"), nullable=False)
    
    # Sync details
    sync_type = Column(String, nullable=False)  # full, incremental
    status = Column(String, nullable=False)  # running, success, failed
    
    # Statistics
    documents_fetched = Column(Integer, default=0)
    documents_new = Column(Integer, default=0)
    documents_updated = Column(Integer, default=0)
    documents_deleted = Column(Integer, default=0)
    
    # Error tracking
    errors = Column(JSON, default=list)
    error_message = Column(Text, nullable=True)
    
    # Timing
    started_at = Column(DateTime, nullable=False)
    completed_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Integer, nullable=True)
    
    # Relationships
    data_source = relationship("DataSource", back_populates="sync_logs")
    
    def __repr__(self):
        return f"<SyncLog {self.id} {self.status}>"


class AuditLog(Base):
    """
    Comprehensive audit logging
    Implements FR-20: Audit logging
    """
    __tablename__ = "audit_logs"
    
    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"), nullable=True)
    
    # Event details
    event_type = Column(String, nullable=False)  # query, login, config_change, etc.
    action = Column(String, nullable=False)
    resource_type = Column(String, nullable=True)
    resource_id = Column(String, nullable=True)
    
    # Context
    ip_address = Column(String, nullable=True)
    user_agent = Column(String, nullable=True)
    
    # Details
    details = Column(JSON, default=dict)
    status = Column(String, nullable=False)  # success, failure
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = relationship("User", back_populates="audit_logs")
    
    def __repr__(self):
        return f"<AuditLog {self.event_type} {self.action}>"


class SystemMetric(Base):
    """
    System performance metrics
    For monitoring and optimization
    """
    __tablename__ = "system_metrics"
    
    id = Column(String, primary_key=True)
    
    # Metric details
    metric_name = Column(String, nullable=False, index=True)
    metric_value = Column(Float, nullable=False)
    metric_unit = Column(String, nullable=True)
    
    # Tags for grouping
    tags = Column(JSON, default=dict)
    
    # Timestamp
    recorded_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    def __repr__(self):
        return f"<SystemMetric {self.metric_name}={self.metric_value}>"
    



"""
Pydantic models for API requests and responses
"""
from pydantic import BaseModel, EmailStr, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


# ============================================================================
# Authentication Models
# ============================================================================

class LoginRequest(BaseModel):
    """Login request"""
    email: EmailStr
    password: str


class LoginResponse(BaseModel):
    """Login response"""
    access_token: str
    token_type: str = "bearer"
    user: "UserResponse"


class TokenResponse(BaseModel):
    """Token response"""
    access_token: str
    token_type: str = "bearer"


# ============================================================================
# User Models
# ============================================================================

class UserRole(str, Enum):
    """User roles"""
    ADMIN = "admin"
    USER = "user"
    AUDITOR = "auditor"


class UserCreate(BaseModel):
    """Create user request"""
    email: EmailStr
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=8)
    role: UserRole = UserRole.USER
    access_level: str = "internal"


class UserUpdate(BaseModel):
    """Update user request"""
    email: Optional[EmailStr] = None
    username: Optional[str] = Field(None, min_length=3, max_length=50)
    role: Optional[UserRole] = None
    access_level: Optional[str] = None
    is_active: Optional[bool] = None


class UserResponse(BaseModel):
    """User response"""
    id: str
    email: str
    username: str
    role: str
    access_level: str
    is_active: bool
    created_at: datetime
    last_login: Optional[datetime]
    
    class Config:
        from_attributes = True


# ============================================================================
# Query Models
# ============================================================================

class QueryRequest(BaseModel):
    """Query request"""
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(10, ge=1, le=50)
    strategy: str = Field("hybrid", pattern="^(hybrid|vector_only|keyword_only)$")
    expand_query: bool = True


class CitationResponse(BaseModel):
    """Citation in query response"""
    source_id: str
    source_title: str
    source_system: str
    relevance_score: float
    excerpt: str
    chunk_id: str


class QueryResponse(BaseModel):
    """Query response"""
    query: str
    answer: str
    citations: List[CitationResponse]
    confidence: float
    has_sufficient_context: bool
    is_reliable: bool
    metadata: Dict[str, Any]


class QueryHistoryResponse(BaseModel):
    """Query history item"""
    id: str
    query_text: str
    answer: Optional[str]
    confidence: Optional[float]
    created_at: datetime
    total_time_ms: Optional[int]
    
    class Config:
        from_attributes = True


# ============================================================================
# Data Source Models
# ============================================================================

class SourceType(str, Enum):
    """Data source types"""
    NOTION = "notion"
    GOOGLE_DRIVE = "google_drive"
    GITHUB = "github"
    PDF = "pdf"
    LOCAL_FILE = "local_file"


class DataSourceCreate(BaseModel):
    """Create data source request"""
    name: str = Field(..., min_length=1, max_length=200)
    source_type: SourceType
    config: Dict[str, Any]
    sync_enabled: bool = True
    sync_schedule: Optional[str] = None


class DataSourceUpdate(BaseModel):
    """Update data source request"""
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    config: Optional[Dict[str, Any]] = None
    sync_enabled: Optional[bool] = None
    sync_schedule: Optional[str] = None
    is_active: Optional[bool] = None


class DataSourceResponse(BaseModel):
    """Data source response"""
    id: str
    name: str
    source_type: str
    sync_enabled: bool
    sync_schedule: Optional[str]
    last_sync_at: Optional[datetime]
    next_sync_at: Optional[datetime]
    is_active: bool
    status: str
    total_documents: int
    total_chunks: int
    created_at: datetime
    
    class Config:
        from_attributes = True


class SyncRequest(BaseModel):
    """Trigger sync request"""
    incremental: bool = True


class SyncResponse(BaseModel):
    """Sync response"""
    message: str
    sync_id: Optional[str]


# ============================================================================
# System Models
# ============================================================================

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    environment: str
    timestamp: datetime


class StatsResponse(BaseModel):
    """System statistics"""
    documents: int
    chunks: int
    queries_total: int
    queries_today: int
    data_sources: int
    users: int


class RateLimitStatus(BaseModel):
    """Rate limit status"""
    requests_this_minute: int
    minute_limit: int
    minute_remaining: int
    requests_this_hour: int
    hour_limit: int
    hour_remaining: int


# ============================================================================
# Error Models
# ============================================================================

class ErrorResponse(BaseModel):
    """Error response"""
    error: str
    message: str
    details: Optional[Dict[str, Any]] = None