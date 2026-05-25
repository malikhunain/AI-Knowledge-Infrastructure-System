# /src/ingestion/gdrive.py
"""
Google Drive connector
Implements FR-1: Source connectivity for Google Drive
"""
from typing import List, Dict, Any
from datetime import datetime, timezone
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google.oauth2 import service_account
import hashlib
import logging
import io

from src.ingestion.base import BaseDataSource, Document, DocumentType

logger = logging.getLogger(__name__)


class GoogleDriveDataSource(BaseDataSource):
    """
    Google Drive connector for AKIS
    Fetches documents from Google Drive
    """
    
    # Supported Google Workspace export formats
    EXPORT_FORMATS = {
        'application/vnd.google-apps.document': ('text/plain', '.txt'),
        'application/vnd.google-apps.spreadsheet': ('text/csv', '.csv'),
        'application/vnd.google-apps.presentation': ('text/plain', '.txt'),
    }
    
    # Supported file MIME types
    SUPPORTED_MIMES = [
        'text/plain',
        'text/markdown',
        'text/html',
        'application/pdf',
        'application/vnd.google-apps.document',
        'application/vnd.google-apps.spreadsheet',
        'application/vnd.google-apps.presentation',
    ]
    
    def __init__(self, source_id: str, config: Dict[str, Any]):
        """
        Initialize Google Drive connector
        
        Config keys:
            - credentials_path: Path to service account JSON file
            - folder_ids: Optional list of folder IDs to sync
            - mime_types: Optional list of MIME types to include
            - max_file_size: Maximum file size in bytes (default: 10MB)
        """
        super().__init__(source_id, config)
        self.credentials_path = config.get("credentials_path")
        self.folder_ids = config.get("folder_ids", [])
        self.mime_types = config.get("mime_types", self.SUPPORTED_MIMES)
        self.max_file_size = config.get("max_file_size", 10 * 1024 * 1024)  # 10MB
        self.service = None
    
    async def connect(self) -> bool:
        """Establish connection to Google Drive"""
        try:
            credentials = service_account.Credentials.from_service_account_file(
                self.credentials_path,
                scopes=['https://www.googleapis.com/auth/drive.readonly']
            )
            
            self.service = build('drive', 'v3', credentials=credentials)
            
            # Test connection
            self.service.about().get(fields="user").execute()
            
            logger.info(f"Connected to Google Drive for source {self.source_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Google Drive: {e}")
            return False
    
    async def disconnect(self):
        """Close Google Drive connection"""
        if self.service:
            self.service.close()
            self.service = None
    
    async def validate_credentials(self) -> bool:
        """Validate Google Drive credentials"""
        try:
            if not self.service:
                return await self.connect()
            
            # Test API access
            self.service.about().get(fields="user").execute()
            return True
        except Exception as e:
            logger.error(f"Google Drive credentials validation failed: {e}")
            return False
    
    async def fetch_all(self) -> List[Document]:
        """
        Fetch all documents from Google Drive
        Implements FR-1: Full sync
        """
        documents = []
        
        try:
            if self.folder_ids:
                # Fetch from specific folders
                for folder_id in self.folder_ids:
                    folder_docs = await self._fetch_folder(folder_id)
                    documents.extend(folder_docs)
            else:
                # Fetch all accessible files
                documents = await self._fetch_files()
            
            logger.info(f"Fetched {len(documents)} documents from Google Drive")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching from Google Drive: {e}")
            return documents
    
    async def fetch_updated(self, since: datetime) -> List[Document]:
        """
        Fetch documents modified since given timestamp
        Implements FR-2: Incremental sync
        """
        documents = []
        
        try:
            # Convert since to RFC 3339 format for Drive API
            since_str = since.isoformat().replace('+00:00', 'Z')
            
            query_parts = [
                f"modifiedTime > '{since_str}'",
                "trashed = false",
            ]
            
            # Add MIME type filter
            if self.mime_types:
                mime_query = " or ".join([f"mimeType = '{mime}'" for mime in self.mime_types])
                query_parts.append(f"({mime_query})")
            
            query = " and ".join(query_parts)
            
            files = self._list_files(query=query)
            
            for file_metadata in files:
                doc = await self._process_file(file_metadata)
                if doc:
                    documents.append(doc)
            
            logger.info(f"Fetched {len(documents)} updated documents from Google Drive since {since}")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching updated documents from Google Drive: {e}")
            return documents
    
    async def fetch_deleted(self, since: datetime) -> List[str]:
        """
        Fetch IDs of deleted files
        Google Drive supports querying trashed files
        """
        deleted_ids = []
        
        try:
            since_str = since.isoformat().replace('+00:00', 'Z')
            query = f"trashed = true and modifiedTime > '{since_str}'"
            
            files = self._list_files(query=query, fields="files(id, name)")
            
            for file_metadata in files:
                doc_id = f"gdrive_{file_metadata['id']}"
                deleted_ids.append(doc_id)
            
            logger.info(f"Detected {len(deleted_ids)} deleted files from Google Drive")
            return deleted_ids
            
        except Exception as e:
            logger.error(f"Error detecting deleted files from Google Drive: {e}")
            return deleted_ids
    
    async def _fetch_folder(self, folder_id: str, recursive: bool = True) -> List[Document]:
        """Fetch all documents from a specific folder"""
        documents = []
        
        try:
            query = f"'{folder_id}' in parents and trashed = false"
            
            files = self._list_files(query=query)
            
            for file_metadata in files:
                mime_type = file_metadata.get('mimeType', '')
                
                # If it's a folder and recursive, fetch its contents
                if mime_type == 'application/vnd.google-apps.folder' and recursive:
                    subfolder_docs = await self._fetch_folder(file_metadata['id'], recursive=True)
                    documents.extend(subfolder_docs)
                elif mime_type in self.mime_types:
                    doc = await self._process_file(file_metadata)
                    if doc:
                        documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching folder {folder_id}: {e}")
            return documents
    
    async def _fetch_files(self, query: str = None) -> List[Document]:
        """Fetch files matching query"""
        documents = []
        
        try:
            if not query:
                query = "trashed = false"
                if self.mime_types:
                    mime_query = " or ".join([f"mimeType = '{mime}'" for mime in self.mime_types])
                    query += f" and ({mime_query})"
            
            files = self._list_files(query=query)
            
            for file_metadata in files:
                doc = await self._process_file(file_metadata)
                if doc:
                    documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching files: {e}")
            return documents
    
    def _list_files(self, query: str, fields: str = None) -> List[Dict]:
        """List files using Google Drive API"""
        if not fields:
            fields = "files(id, name, mimeType, size, createdTime, modifiedTime, owners, webViewLink)"
        
        files = []
        page_token = None
        
        while True:
            try:
                response = self.service.files().list(
                    q=query,
                    spaces='drive',
                    fields=f"nextPageToken, {fields}",
                    pageToken=page_token,
                    pageSize=100
                ).execute()
                
                files.extend(response.get('files', []))
                page_token = response.get('nextPageToken')
                
                if not page_token:
                    break
                    
            except Exception as e:
                logger.error(f"Error listing files: {e}")
                break
        
        return files
    
    async def _process_file(self, file_metadata: Dict) -> Document:
        """Process a single Google Drive file"""
        try:
            file_id = file_metadata['id']
            mime_type = file_metadata.get('mimeType', '')
            file_size = int(file_metadata.get('size', 0))
            
            # Check file size
            if file_size > self.max_file_size:
                logger.debug(f"Skipping {file_metadata['name']}: file too large ({file_size} bytes)")
                return None
            
            # Download or export file content
            content = await self._get_file_content(file_id, mime_type)
            
            if not content:
                return None
            
            # Parse dates
            created_time = datetime.fromisoformat(
                file_metadata['createdTime'].replace('Z', '+00:00')
            )
            modified_time = datetime.fromisoformat(
                file_metadata['modifiedTime'].replace('Z', '+00:00')
            )
            
            # Get owner/author
            owners = file_metadata.get('owners', [])
            author = owners[0].get('displayName') if owners else None
            
            # Calculate checksum
            checksum = hashlib.md5(content.encode()).hexdigest()
            
            # Determine document type
            doc_type = self._determine_doc_type(mime_type, file_metadata['name'])
            
            # Generate document ID
            doc_id = f"gdrive_{file_id}"
            
            return Document(
                id=doc_id,
                content=content,
                source_system="google_drive",
                source_id=file_id,
                title=file_metadata['name'],
                doc_type=doc_type,
                author=author,
                created_at=created_time,
                modified_at=modified_time,
                access_level="internal",
                url=file_metadata.get('webViewLink', ''),
                checksum=checksum,
                metadata={
                    "mime_type": mime_type,
                    "file_size": file_size,
                    "owners": [owner.get('displayName') for owner in owners]
                }
            )
            
        except Exception as e:
            logger.error(f"Error processing Google Drive file: {e}")
            return None
    
    async def _get_file_content(self, file_id: str, mime_type: str) -> str:
        """Download or export file content"""
        try:
            # Google Workspace files need to be exported
            if mime_type in self.EXPORT_FORMATS:
                export_mime, _ = self.EXPORT_FORMATS[mime_type]
                request = self.service.files().export_media(
                    fileId=file_id,
                    mimeType=export_mime
                )
            else:
                # Regular files can be downloaded
                request = self.service.files().get_media(fileId=file_id)
            
            # Download content
            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request)
            
            done = False
            while not done:
                status, done = downloader.next_chunk()
            
            # Decode content
            content = fh.getvalue().decode('utf-8', errors='ignore')
            return content
            
        except Exception as e:
            logger.error(f"Error downloading file {file_id}: {e}")
            return None
    
    def _determine_doc_type(self, mime_type: str, filename: str) -> DocumentType:
        """Determine document type from MIME type"""
        if 'pdf' in mime_type:
            return DocumentType.PDF
        elif 'markdown' in mime_type or filename.endswith('.md'):
            return DocumentType.MARKDOWN
        elif 'html' in mime_type:
            return DocumentType.HTML
        elif 'google-apps' in mime_type:
            return DocumentType.TEXT
        else:
            return DocumentType.TEXT