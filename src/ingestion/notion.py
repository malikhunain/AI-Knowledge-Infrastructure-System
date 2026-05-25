# /src/ingestion/notion.py
"""
Notion data source connector
Implements FR-1: Source connectivity for Notion
"""
from typing import List, Dict, Any
from datetime import datetime
from notion_client import AsyncClient
import hashlib
import logging

from src.ingestion.base import BaseDataSource, Document, DocumentType

logger = logging.getLogger(__name__)


class NotionDataSource(BaseDataSource):
    """
    Notion connector for AKIS
    Fetches pages and databases from Notion workspace
    """
    
    def __init__(self, source_id: str, config: Dict[str, Any]):
        """
        Initialize Notion connector
        
        Config keys:
            - api_key: Notion integration token
            - database_ids: Optional list of specific database IDs to sync
            - page_ids: Optional list of specific page IDs to sync
        """
        super().__init__(source_id, config)
        self.client = None
        self.api_key = config.get("api_key")
        self.database_ids = config.get("database_ids", [])
        self.page_ids = config.get("page_ids", [])
    
    async def connect(self) -> bool:
        """Establish connection to Notion"""
        try:
            self.client = AsyncClient(auth=self.api_key)
            # Test connection
            await self.client.search(query="", page_size=1)
            logger.info(f"Connected to Notion for source {self.source_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Notion: {e}")
            return False
    
    async def disconnect(self):
        """Close Notion connection"""
        if self.client:
            await self.client.aclose()
            self.client = None
    
    async def validate_credentials(self) -> bool:
        """Validate Notion API key"""
        try:
            if not self.client:
                self.client = AsyncClient(auth=self.api_key)
            
            # Try to list users (basic API test)
            await self.client.users.list()
            return True
        except Exception as e:
            logger.error(f"Notion credentials validation failed: {e}")
            return False
    
    async def fetch_all(self) -> List[Document]:
        """
        Fetch all accessible pages and databases
        Implements FR-1: Full sync
        """
        documents = []
        
        try:
            # If specific databases/pages are configured, fetch only those
            if self.database_ids:
                for db_id in self.database_ids:
                    docs = await self._fetch_database(db_id)
                    documents.extend(docs)
            
            if self.page_ids:
                for page_id in self.page_ids:
                    doc = await self._fetch_page(page_id)
                    if doc:
                        documents.append(doc)
            
            # Otherwise, search for all accessible pages
            if not self.database_ids and not self.page_ids:
                has_more = True
                start_cursor = None
                
                while has_more:
                    response = await self.client.search(
                        filter={"property": "object", "value": "page"},
                        start_cursor=start_cursor,
                        page_size=100
                    )
                    
                    for page in response["results"]:
                        doc = await self._convert_page_to_document(page)
                        if doc:
                            documents.append(doc)
                    
                    has_more = response.get("has_more", False)
                    start_cursor = response.get("next_cursor")
            
            logger.info(f"Fetched {len(documents)} documents from Notion")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching from Notion: {e}")
            return documents
    
    async def fetch_updated(self, since: datetime) -> List[Document]:
        """
        Fetch documents modified since given timestamp
        Implements FR-2: Incremental sync
        """
        documents = []
        
        try:
            # Notion API supports filtering by last_edited_time
            has_more = True
            start_cursor = None
            
            while has_more:
                response = await self.client.search(
                    filter={
                        "property": "object",
                        "value": "page"
                    },
                    sort={
                        "direction": "descending",
                        "timestamp": "last_edited_time"
                    },
                    start_cursor=start_cursor,
                    page_size=100
                )
                
                for page in response["results"]:
                    last_edited = datetime.fromisoformat(
                        page["last_edited_time"].replace("Z", "+00:00")
                    )
                    
                    # Stop if we've reached pages older than 'since'
                    if last_edited < since:
                        has_more = False
                        break
                    
                    doc = await self._convert_page_to_document(page)
                    if doc:
                        documents.append(doc)
                
                has_more = has_more and response.get("has_more", False)
                start_cursor = response.get("next_cursor")
            
            logger.info(f"Fetched {len(documents)} updated documents from Notion since {since}")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching updated documents from Notion: {e}")
            return documents
    
    async def fetch_deleted(self, since: datetime) -> List[str]:
        """
        Get IDs of deleted pages
        Note: Notion API has limited support for detecting deletions
        """
        # Notion doesn't provide a straightforward way to detect deletions
        # This would require maintaining a local cache and comparing
        # For now, return empty list
        logger.warning("Notion deletion detection not fully implemented")
        return []
    
    async def _fetch_database(self, database_id: str) -> List[Document]:
        """Fetch all pages from a Notion database"""
        documents = []
        
        try:
            has_more = True
            start_cursor = None
            
            while has_more:
                response = await self.client.databases.query(
                    database_id=database_id,
                    start_cursor=start_cursor,
                    page_size=100
                )
                
                for page in response["results"]:
                    doc = await self._convert_page_to_document(page)
                    if doc:
                        documents.append(doc)
                
                has_more = response.get("has_more", False)
                start_cursor = response.get("next_cursor")
            
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching database {database_id}: {e}")
            return documents
    
    async def _fetch_page(self, page_id: str) -> Document:
        """Fetch a single Notion page"""
        try:
            page = await self.client.pages.retrieve(page_id=page_id)
            return await self._convert_page_to_document(page)
        except Exception as e:
            logger.error(f"Error fetching page {page_id}: {e}")
            return None
    
    async def _convert_page_to_document(self, page: dict) -> Document:
        """Convert Notion page to AKIS Document"""
        try:
            page_id = page["id"]
            
            # Get page content (blocks)
            content = await self._get_page_content(page_id)
            
            # Extract title
            title = self._extract_title(page)
            
            # Extract dates
            created_time = datetime.fromisoformat(
                page["created_time"].replace("Z", "+00:00")
            )
            modified_time = datetime.fromisoformat(
                page["last_edited_time"].replace("Z", "+00:00")
            )
            
            # Calculate checksum for change detection
            checksum = hashlib.md5(content.encode()).hexdigest()
            
            # Get page URL
            url = page.get("url", "")
            
            # Extract author if available
            author = None
            if "created_by" in page:
                created_by = page["created_by"]
                author = created_by.get("name", created_by.get("id", "Unknown"))
            
            return Document(
                id=f"notion_{page_id}",
                content=content,
                source_system="notion",
                source_id=page_id,
                title=title,
                doc_type=DocumentType.MARKDOWN,
                author=author,
                created_at=created_time,
                modified_at=modified_time,
                access_level="internal",
                url=url,
                checksum=checksum,
                metadata={
                    "notion_parent": page.get("parent", {}),
                    "notion_properties": page.get("properties", {}),
                    "archived": page.get("archived", False)
                }
            )
            
        except Exception as e:
            logger.error(f"Error converting Notion page to document: {e}")
            return None
    
    async def _get_page_content(self, page_id: str) -> str:
        """Fetch and convert page blocks to markdown"""
        try:
            blocks = []
            has_more = True
            start_cursor = None
            
            while has_more:
                response = await self.client.blocks.children.list(
                    block_id=page_id,
                    start_cursor=start_cursor,
                    page_size=100
                )
                
                blocks.extend(response["results"])
                has_more = response.get("has_more", False)
                start_cursor = response.get("next_cursor")
            
            # Convert blocks to markdown
            content = self._blocks_to_markdown(blocks)
            return content
            
        except Exception as e:
            logger.error(f"Error fetching page content: {e}")
            return ""
    
    def _blocks_to_markdown(self, blocks: List[dict]) -> str:
        """Convert Notion blocks to markdown text"""
        markdown_parts = []
        
        for block in blocks:
            block_type = block["type"]
            
            if block_type == "paragraph":
                text = self._rich_text_to_plain(block["paragraph"]["rich_text"])
                markdown_parts.append(text)
                
            elif block_type == "heading_1":
                text = self._rich_text_to_plain(block["heading_1"]["rich_text"])
                markdown_parts.append(f"# {text}")
                
            elif block_type == "heading_2":
                text = self._rich_text_to_plain(block["heading_2"]["rich_text"])
                markdown_parts.append(f"## {text}")
                
            elif block_type == "heading_3":
                text = self._rich_text_to_plain(block["heading_3"]["rich_text"])
                markdown_parts.append(f"### {text}")
                
            elif block_type == "bulleted_list_item":
                text = self._rich_text_to_plain(block["bulleted_list_item"]["rich_text"])
                markdown_parts.append(f"- {text}")
                
            elif block_type == "numbered_list_item":
                text = self._rich_text_to_plain(block["numbered_list_item"]["rich_text"])
                markdown_parts.append(f"1. {text}")
                
            elif block_type == "code":
                code_text = self._rich_text_to_plain(block["code"]["rich_text"])
                language = block["code"].get("language", "")
                markdown_parts.append(f"```{language}\n{code_text}\n```")
                
            elif block_type == "quote":
                text = self._rich_text_to_plain(block["quote"]["rich_text"])
                markdown_parts.append(f"> {text}")
        
        return "\n\n".join(markdown_parts)
    
    def _rich_text_to_plain(self, rich_text: List[dict]) -> str:
        """Convert Notion rich text to plain text"""
        return "".join([text["plain_text"] for text in rich_text])
    
    def _extract_title(self, page: dict) -> str:
        """Extract title from Notion page"""
        # Try to get title from properties
        properties = page.get("properties", {})
        
        for prop_name, prop_value in properties.items():
            if prop_value["type"] == "title":
                title_content = prop_value.get("title", [])
                if title_content:
                    return self._rich_text_to_plain(title_content)
        
        # Fallback to page ID
        return f"Notion Page {page['id']}"