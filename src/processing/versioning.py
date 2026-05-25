# /src/processing/versioning.py
"""
Document versioning system
Implements FR-6: Versioning
"""
from typing import Optional, List, Dict, Any
from datetime import datetime
from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import AsyncSession
import logging

from src.models import Document as DBDocument
from src.ingestion.base import Document

logger = logging.getLogger(__name__)


class VersionManager:
    """
    Manages document versions and tracks changes
    Implements FR-6: Versioning
    """
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def get_document_version(
        self, 
        document_id: str, 
        version: Optional[int] = None
    ) -> Optional[DBDocument]:
        """
        Get specific version of a document
        
        Args:
            document_id: Document ID
            version: Version number (None for latest)
            
        Returns:
            Document at specified version or None
        """
        try:
            if version is None:
                # Get latest version
                result = await self.session.execute(
                    select(DBDocument)
                    .where(DBDocument.id == document_id)
                    .order_by(DBDocument.version.desc())
                    .limit(1)
                )
            else:
                # Get specific version
                result = await self.session.execute(
                    select(DBDocument)
                    .where(
                        and_(
                            DBDocument.id == document_id,
                            DBDocument.version == version
                        )
                    )
                )
            
            return result.scalar_one_or_none()
            
        except Exception as e:
            logger.error(f"Error getting document version: {e}")
            return None
    
    async def get_version_history(self, document_id: str) -> List[DBDocument]:
        """
        Get all versions of a document
        
        Args:
            document_id: Document ID
            
        Returns:
            List of all document versions, ordered by version
        """
        try:
            result = await self.session.execute(
                select(DBDocument)
                .where(DBDocument.id == document_id)
                .order_by(DBDocument.version.asc())
            )
            
            return result.scalars().all()
            
        except Exception as e:
            logger.error(f"Error getting version history: {e}")
            return []
    
    async def create_new_version(
        self,
        original_doc: DBDocument,
        updated_content: Document
    ) -> DBDocument:
        """
        Create a new version of an existing document
        
        Args:
            original_doc: Existing document from database
            updated_content: New content
            
        Returns:
            New version of document
        """
        try:
            # Calculate what changed
            changes = self._detect_changes(original_doc, updated_content)
            
            # Create new version
            new_version = DBDocument(
                id=original_doc.id,
                data_source_id=original_doc.data_source_id,
                source_id=original_doc.source_id,
                source_url=updated_content.url or original_doc.source_url,
                title=updated_content.title,
                doc_type=updated_content.doc_type,
                content_hash=updated_content.checksum,
                author=updated_content.author or original_doc.author,
                created_at_source=original_doc.created_at_source,
                modified_at_source=updated_content.modified_at,
                access_level=updated_content.access_level,
                tags=updated_content.tags or original_doc.tags,
                version=original_doc.version + 1,
                checksum=updated_content.checksum,
                parent_version_id=original_doc.id,
                processing_status="pending",
                metadata={
                    **original_doc.metadata,
                    **updated_content.metadata,
                    'version_changes': changes,
                    'version_created_at': datetime.utcnow().isoformat()
                }
            )
            
            self.session.add(new_version)
            await self.session.flush()
            
            logger.info(f"Created version {new_version.version} for document {original_doc.id}")
            return new_version
            
        except Exception as e:
            logger.error(f"Error creating new version: {e}")
            raise
    
    async def should_create_version(
        self,
        existing_doc: DBDocument,
        new_content: Document
    ) -> bool:
        """
        Determine if a new version should be created
        
        Args:
            existing_doc: Existing document
            new_content: New content
            
        Returns:
            True if content has changed significantly
        """
        # Check if checksum changed
        if existing_doc.checksum == new_content.checksum:
            return False
        
        # Check if content hash changed
        if existing_doc.content_hash == new_content.checksum:
            return False
        
        # Content has changed
        return True
    
    async def cleanup_old_versions(
        self,
        document_id: str,
        keep_versions: int = 5
    ) -> int:
        """
        Remove old versions, keeping only recent ones
        
        Args:
            document_id: Document ID
            keep_versions: Number of versions to keep
            
        Returns:
            Number of versions deleted
        """
        try:
            # Get all versions
            versions = await self.get_version_history(document_id)
            
            if len(versions) <= keep_versions:
                return 0  # Nothing to delete
            
            # Delete older versions
            versions_to_delete = versions[:-keep_versions]
            deleted_count = 0
            
            for version in versions_to_delete:
                await self.session.delete(version)
                deleted_count += 1
            
            await self.session.flush()
            
            logger.info(f"Deleted {deleted_count} old versions for document {document_id}")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error cleaning up old versions: {e}")
            return 0
    
    async def get_version_diff(
        self,
        document_id: str,
        version1: int,
        version2: int
    ) -> Dict[str, Any]:
        """
        Get differences between two versions
        
        Args:
            document_id: Document ID
            version1: First version number
            version2: Second version number
            
        Returns:
            Dictionary describing differences
        """
        try:
            # Get both versions
            doc1 = await self.get_document_version(document_id, version1)
            doc2 = await self.get_document_version(document_id, version2)
            
            if not doc1 or not doc2:
                return {}
            
            # Calculate differences
            diff = {
                'version1': version1,
                'version2': version2,
                'title_changed': doc1.title != doc2.title,
                'author_changed': doc1.author != doc2.author,
                'content_changed': doc1.content_hash != doc2.content_hash,
                'modified_at_diff': (doc2.modified_at_source - doc1.modified_at_source).total_seconds() if doc1.modified_at_source and doc2.modified_at_source else None,
                'changes': self._detect_changes(doc1, doc2)
            }
            
            return diff
            
        except Exception as e:
            logger.error(f"Error getting version diff: {e}")
            return {}
    
    def _detect_changes(
        self,
        old_doc: DBDocument,
        new_content: Document
    ) -> Dict[str, Any]:
        """
        Detect what changed between versions
        
        Args:
            old_doc: Original document
            new_content: New content
            
        Returns:
            Dictionary of changes
        """
        changes = {}
        
        # Title change
        if old_doc.title != new_content.title:
            changes['title'] = {
                'old': old_doc.title,
                'new': new_content.title
            }
        
        # Author change
        if old_doc.author != new_content.author:
            changes['author'] = {
                'old': old_doc.author,
                'new': new_content.author
            }
        
        # Content change (just flag, don't store full diff)
        if old_doc.content_hash != new_content.checksum:
            changes['content'] = 'modified'
        
        # Metadata changes
        if old_doc.metadata != new_content.metadata:
            changes['metadata'] = 'modified'
        
        return changes
    
    async def restore_version(
        self,
        document_id: str,
        target_version: int
    ) -> Optional[DBDocument]:
        """
        Restore a document to a previous version
        Creates a new version with old content
        
        Args:
            document_id: Document ID
            target_version: Version to restore
            
        Returns:
            New version with restored content
        """
        try:
            # Get current version
            current = await self.get_document_version(document_id)
            if not current:
                return None
            
            # Get target version
            target = await self.get_document_version(document_id, target_version)
            if not target:
                return None
            
            # Create new version with target content
            restored = DBDocument(
                id=document_id,
                data_source_id=current.data_source_id,
                source_id=current.source_id,
                source_url=target.source_url,
                title=target.title,
                doc_type=target.doc_type,
                content_hash=target.content_hash,
                author=target.author,
                created_at_source=current.created_at_source,
                modified_at_source=datetime.utcnow(),
                access_level=target.access_level,
                tags=target.tags,
                version=current.version + 1,
                checksum=target.checksum,
                parent_version_id=current.id,
                processing_status="pending",
                metadata={
                    **target.metadata,
                    'restored_from_version': target_version,
                    'restored_at': datetime.utcnow().isoformat()
                }
            )
            
            self.session.add(restored)
            await self.session.flush()
            
            logger.info(f"Restored document {document_id} to version {target_version}")
            return restored
            
        except Exception as e:
            logger.error(f"Error restoring version: {e}")
            return None
    
    async def get_latest_versions(
        self,
        data_source_id: str,
        limit: int = 100
    ) -> List[DBDocument]:
        """
        Get latest versions of all documents from a data source
        
        Args:
            data_source_id: Data source ID
            limit: Maximum number of documents to return
            
        Returns:
            List of latest document versions
        """
        try:
            # This query gets the highest version for each document
            from sqlalchemy import func
            
            # Subquery to get max version per document
            subquery = (
                select(
                    DBDocument.id,
                    func.max(DBDocument.version).label('max_version')
                )
                .where(DBDocument.data_source_id == data_source_id)
                .group_by(DBDocument.id)
                .subquery()
            )
            
            # Join to get full document records
            result = await self.session.execute(
                select(DBDocument)
                .join(
                    subquery,
                    and_(
                        DBDocument.id == subquery.c.id,
                        DBDocument.version == subquery.c.max_version
                    )
                )
                .limit(limit)
            )
            
            return result.scalars().all()
            
        except Exception as e:
            logger.error(f"Error getting latest versions: {e}")
            return []