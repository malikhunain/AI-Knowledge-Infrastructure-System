# /src/ingestion/scheduler.py
"""
Ingestion scheduler using Celery
Implements FR-3: Scheduling, FR-2: Incremental sync
"""
from celery import Celery
from celery.schedules import crontab
from datetime import datetime
from typing import Dict, Any
import uuid
import logging

from config.settings import settings
from src.ingestion.base import BaseDataSource
from src.ingestion.notion import NotionDataSource
from src.ingestion.pdf import PDFDataSource
from src.ingestion.github import GitHubDataSource
from src.ingestion.gdrive import GoogleDriveDataSource
from src.processing.chunker import DocumentChunker
from src.models import DataSource, Document as DBDocument, Chunk as DBChunk, SyncLog, SourceType
from src.utils.db import get_db_session

logger = logging.getLogger(__name__)

# Initialize Celery app
celery_app = Celery(
    'akis_ingestion',
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL
)

celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
)


# Connector mapping
CONNECTOR_MAP = {
    SourceType.NOTION: NotionDataSource,
    SourceType.PDF: PDFDataSource,
    SourceType.GITHUB: GitHubDataSource,
    SourceType.GOOGLE_DRIVE: GoogleDriveDataSource,
}


@celery_app.task(name='akis.sync_data_source')
async def sync_data_source(data_source_id: str, incremental: bool = True):
    """
    Sync a single data source
    Implements FR-2: Incremental sync, FR-3: Scheduling
    
    Args:
        data_source_id: ID of data source to sync
        incremental: If True, only fetch updated documents
    """
    session = await get_db_session()
    sync_log_id = str(uuid.uuid4())
    
    try:
        # Load data source from database
        data_source = await session.get(DataSource, data_source_id)
        
        if not data_source or not data_source.is_active:
            logger.warning(f"Data source {data_source_id} not found or inactive")
            return
        
        # Create sync log
        sync_log = SyncLog(
            id=sync_log_id,
            data_source_id=data_source_id,
            sync_type="incremental" if incremental else "full",
            status="running",
            started_at=datetime.utcnow()
        )
        session.add(sync_log)
        await session.commit()
        
        # Update data source status
        data_source.status = "syncing"
        await session.commit()
        
        logger.info(f"Starting sync for {data_source.name} ({data_source.source_type})")
        
        # Get appropriate connector
        connector_class = CONNECTOR_MAP.get(data_source.source_type)
        if not connector_class:
            raise ValueError(f"Unsupported source type: {data_source.source_type}")
        
        # Initialize connector
        connector = connector_class(
            source_id=data_source_id,
            config=data_source.config
        )
        
        # Perform sync
        sync_result = await connector.sync(incremental=incremental)
        
        # Process fetched documents
        if sync_result.success:
            # Get documents from sync result (need to implement this properly)
            # For now, fetch documents from connector
            if incremental and data_source.last_sync_at:
                documents = await connector.fetch_updated(data_source.last_sync_at)
            else:
                documents = await connector.fetch_all()
            
            # Process and store documents
            await process_documents(session, data_source, documents)
            
            # Update sync log
            sync_log.status = "success"
            sync_log.documents_fetched = len(documents)
            sync_log.documents_new = len([d for d in documents if d.version == 1])
            sync_log.documents_updated = len([d for d in documents if d.version > 1])
            
            # Update data source
            data_source.status = "success"
            data_source.last_sync_at = datetime.utcnow()
            data_source.last_error = None
            data_source.total_documents = await get_document_count(session, data_source_id)
            
            logger.info(f"Successfully synced {len(documents)} documents from {data_source.name}")
        else:
            # Sync failed
            sync_log.status = "failed"
            sync_log.errors = sync_result.errors
            sync_log.error_message = "; ".join(sync_result.errors)
            
            data_source.status = "error"
            data_source.last_error = sync_log.error_message
            
            logger.error(f"Sync failed for {data_source.name}: {sync_log.error_message}")
        
        # Update completion time
        sync_log.completed_at = datetime.utcnow()
        sync_log.duration_seconds = int(
            (sync_log.completed_at - sync_log.started_at).total_seconds()
        )
        
        await session.commit()
        
    except Exception as e:
        logger.error(f"Error syncing data source {data_source_id}: {e}", exc_info=True)
        
        # Update sync log with error
        sync_log = await session.get(SyncLog, sync_log_id)
        if sync_log:
            sync_log.status = "failed"
            sync_log.error_message = str(e)
            sync_log.completed_at = datetime.utcnow()
            await session.commit()
        
    finally:
        await session.close()


async def process_documents(session, data_source: DataSource, documents: list):
    """
    Process and store documents with chunking
    Implements FR-4: Content chunking, FR-5: Metadata enrichment, FR-6: Versioning
    """
    from src.indexing.vector_store import VectorStore
    from src.indexing.keyword_store import KeywordStore
    from src.processing.metadata import MetadataEnricher, ContentCleaner
    from src.processing.versioning import VersionManager
    
    # Initialize processors
    chunker = DocumentChunker()
    vector_store = VectorStore()
    keyword_store = KeywordStore()
    enricher = MetadataEnricher()
    cleaner = ContentCleaner()
    version_manager = VersionManager(session)
    
    for doc in documents:
        try:
            # Clean content (FR-5)
            doc = cleaner.clean_document(doc)
            
            # Enrich metadata (FR-5)
            doc = enricher.enrich_document(doc)
            
            # Check if document already exists
            existing_doc = await session.get(DBDocument, doc.id)
            
            if existing_doc:
                # Check if document changed using version manager (FR-6)
                should_version = await version_manager.should_create_version(existing_doc, doc)
                
                if not should_version:
                    logger.debug(f"Document {doc.id} unchanged, skipping")
                    continue
                
                # Create new version (FR-6)
                db_doc = await version_manager.create_new_version(existing_doc, doc)
            else:
                # New document
            
            # Store document metadata
            db_doc = DBDocument(
                id=doc.id,
                data_source_id=data_source.id,
                source_id=doc.source_id,
                source_url=doc.url,
                title=doc.title,
                doc_type=doc.doc_type,
                content_hash=doc.checksum,
                author=doc.author,
                created_at_source=doc.created_at,
                modified_at_source=doc.modified_at,
                access_level=doc.access_level,
                tags=doc.tags,
                version=doc.version,
                checksum=doc.checksum,
                parent_version_id=doc.parent_version_id if doc.version > 1 else None,
                processing_status="processing",
                metadata=doc.metadata
            )
            
            session.add(db_doc)
            await session.flush()
            
            # Chunk document (FR-4)
            chunks = chunker.chunk_document(doc)
            
            # Store chunks and create embeddings
            for chunk in chunks:
                db_chunk = DBChunk(
                    id=chunk.chunk_id,
                    document_id=doc.id,
                    content=chunk.content,
                    chunk_index=chunk.chunk_index,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    source_system=doc.source_system,
                    doc_type=doc.doc_type,
                    access_level=doc.access_level,
                    metadata=chunk.metadata
                )
                
                session.add(db_chunk)
            
            await session.flush()
            
            # Index chunks (FR-7, FR-8)
            await vector_store.add_chunks(chunks)
            
            for chunk in chunks:
                await keyword_store.index_chunk(chunk)
            
            # Update document status
            db_doc.processing_status = "indexed"
            db_doc.chunk_count = len(chunks)
            db_doc.indexed_at = datetime.utcnow()
            
            logger.info(f"Processed document {doc.id} with {len(chunks)} chunks")
            
        except Exception as e:
            logger.error(f"Error processing document {doc.id}: {e}")
            if existing_doc:
                existing_doc.processing_status = "error"
            continue
    
    await session.commit()


async def get_document_count(session, data_source_id: str) -> int:
    """Get total document count for a data source"""
    from sqlalchemy import select, func
    result = await session.execute(
        select(func.count()).select_from(DBDocument).where(
            DBDocument.data_source_id == data_source_id
        )
    )
    return result.scalar()


@celery_app.task(name='akis.sync_all_sources')
async def sync_all_sources(incremental: bool = True):
    """
    Sync all active data sources
    Can be scheduled to run periodically
    """
    session = await get_db_session()
    
    try:
        # Get all active data sources
        from sqlalchemy import select
        result = await session.execute(
            select(DataSource).where(
                DataSource.is_active == True,
                DataSource.sync_enabled == True
            )
        )
        data_sources = result.scalars().all()
        
        logger.info(f"Starting sync for {len(data_sources)} data sources")
        
        for data_source in data_sources:
            # Queue individual sync tasks
            sync_data_source.delay(data_source.id, incremental=incremental)
        
    finally:
        await session.close()


# Scheduled tasks (FR-3)
celery_app.conf.beat_schedule = {
    'sync-all-sources-daily': {
        'task': 'akis.sync_all_sources',
        'schedule': crontab(hour=2, minute=0),  # Run at 2 AM daily
        'kwargs': {'incremental': True}
    },
}


@celery_app.task(name='akis.cleanup_old_versions')
async def cleanup_old_versions(days_to_keep: int = 30):
    """
    Cleanup old document versions
    Keep only recent versions to save storage
    """
    session = await get_db_session()
    
    try:
        from sqlalchemy import select
        from datetime import timedelta
        
        cutoff_date = datetime.utcnow() - timedelta(days=days_to_keep)
        
        # Find old versions
        result = await session.execute(
            select(DBDocument).where(
                DBDocument.version > 1,
                DBDocument.created_at < cutoff_date
            )
        )
        old_docs = result.scalars().all()
        
        logger.info(f"Cleaning up {len(old_docs)} old document versions")
        
        for doc in old_docs:
            await session.delete(doc)
        
        await session.commit()
        logger.info(f"Cleanup completed")
        
    except Exception as e:
        logger.error(f"Error during cleanup: {e}")
        await session.rollback()
    finally:
        await session.close()