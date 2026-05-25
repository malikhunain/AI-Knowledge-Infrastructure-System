# /src/indexing/keyword_store.py
"""
Keyword store implementation for exact match search
Implements FR-8: Keyword indexing
"""
from typing import List, Dict, Any, Optional
from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk
import logging

from config.settings import settings
from src.processing.chunker import Chunk

logger = logging.getLogger(__name__)


class KeywordStore:
    """
    Elasticsearch-based keyword search
    Implements FR-8: Keyword indexing with BM25
    """
    
    def __init__(self):
        """Initialize Elasticsearch client"""
        self.client = AsyncElasticsearch(
            [f"http://{settings.ELASTICSEARCH_HOST}:{settings.ELASTICSEARCH_PORT}"],
            verify_certs=False,
            request_timeout=30
        )
        self.index_name = settings.ELASTICSEARCH_INDEX
        
    async def initialize(self):
        """Initialize Elasticsearch index with mapping"""
        try:
            # Check if index exists
            exists = await self.client.indices.exists(index=self.index_name)
            
            if not exists:
                # Create index with mapping
                await self.client.indices.create(
                    index=self.index_name,
                    body={
                        "settings": {
                            "number_of_shards": 1,
                            "number_of_replicas": 1,
                            "analysis": {
                                "analyzer": {
                                    "custom_analyzer": {
                                        "type": "custom",
                                        "tokenizer": "standard",
                                        "filter": ["lowercase", "stop", "snowball"]
                                    }
                                }
                            }
                        },
                        "mappings": {
                            "properties": {
                                "chunk_id": {"type": "keyword"},
                                "document_id": {"type": "keyword"},
                                "content": {
                                    "type": "text",
                                    "analyzer": "custom_analyzer",
                                    "fields": {
                                        "keyword": {"type": "keyword"}
                                    }
                                },
                                "source_system": {"type": "keyword"},
                                "doc_type": {"type": "keyword"},
                                "access_level": {"type": "keyword"},
                                "author": {"type": "keyword"},
                                "created_at": {"type": "date"},
                                "chunk_index": {"type": "integer"},
                                "start_char": {"type": "integer"},
                                "end_char": {"type": "integer"},
                                "metadata": {"type": "object", "enabled": False}
                            }
                        }
                    }
                )
                logger.info(f"Created Elasticsearch index: {self.index_name}")
            else:
                logger.info(f"Elasticsearch index already exists: {self.index_name}")
                
        except Exception as e:
            logger.error(f"Error initializing Elasticsearch index: {e}")
            raise
    
    async def index_chunk(self, chunk: Chunk) -> bool:
        """
        Index a single chunk
        Implements FR-8: Keyword indexing
        
        Args:
            chunk: Chunk to index
            
        Returns:
            True if successful
        """
        try:
            doc = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "content": chunk.content,
                "source_system": chunk.source_system,
                "doc_type": chunk.doc_type.value,
                "access_level": chunk.access_level,
                "author": chunk.author or "unknown",
                "created_at": chunk.created_at.isoformat() if chunk.created_at else None,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "metadata": chunk.metadata
            }
            
            await self.client.index(
                index=self.index_name,
                id=chunk.chunk_id,
                document=doc
            )
            
            logger.debug(f"Indexed chunk {chunk.chunk_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error indexing chunk {chunk.chunk_id}: {e}")
            return False
    
    async def index_chunks_bulk(self, chunks: List[Chunk]) -> bool:
        """
        Bulk index multiple chunks
        More efficient than indexing one by one
        
        Args:
            chunks: List of chunks to index
            
        Returns:
            True if successful
        """
        if not chunks:
            return True
        
        try:
            # Prepare bulk actions
            actions = []
            for chunk in chunks:
                action = {
                    "_index": self.index_name,
                    "_id": chunk.chunk_id,
                    "_source": {
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "content": chunk.content,
                        "source_system": chunk.source_system,
                        "doc_type": chunk.doc_type.value,
                        "access_level": chunk.access_level,
                        "author": chunk.author or "unknown",
                        "created_at": chunk.created_at.isoformat() if chunk.created_at else None,
                        "chunk_index": chunk.chunk_index,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                        "metadata": chunk.metadata
                    }
                }
                actions.append(action)
            
            # Execute bulk indexing
            success, failed = await async_bulk(self.client, actions, raise_on_error=False)
            
            logger.info(f"Bulk indexed {success} chunks, {len(failed)} failed")
            return len(failed) == 0
            
        except Exception as e:
            logger.error(f"Error in bulk indexing: {e}", exc_info=True)
            return False
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Keyword search using BM25
        Implements FR-8: Keyword search
        
        Args:
            query: Search query
            top_k: Number of results to return
            filters: Metadata filters
            
        Returns:
            List of search results with scores
        """
        try:
            # Build query
            must_clauses = [
                {
                    "match": {
                        "content": {
                            "query": query,
                            "operator": "or"
                        }
                    }
                }
            ]
            
            # Add filters
            filter_clauses = self._build_filters(filters) if filters else []
            
            search_body = {
                "query": {
                    "bool": {
                        "must": must_clauses,
                        "filter": filter_clauses
                    }
                },
                "size": top_k,
                "highlight": {
                    "fields": {
                        "content": {
                            "fragment_size": 150,
                            "number_of_fragments": 3
                        }
                    }
                }
            }
            
            # Execute search
            response = await self.client.search(
                index=self.index_name,
                body=search_body
            )
            
            # Format results
            results = []
            for hit in response['hits']['hits']:
                result = {
                    'chunk_id': hit['_id'],
                    'content': hit['_source']['content'],
                    'metadata': {
                        'document_id': hit['_source']['document_id'],
                        'source_system': hit['_source']['source_system'],
                        'doc_type': hit['_source']['doc_type'],
                        'access_level': hit['_source']['access_level'],
                        'author': hit['_source']['author'],
                        'chunk_index': hit['_source']['chunk_index']
                    },
                    'score': hit['_score'],
                    'highlights': hit.get('highlight', {}).get('content', [])
                }
                results.append(result)
            
            logger.info(f"Keyword search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error in keyword search: {e}", exc_info=True)
            return []
    
    async def search_phrase(
        self,
        phrase: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Exact phrase search
        
        Args:
            phrase: Exact phrase to search
            top_k: Number of results
            filters: Metadata filters
            
        Returns:
            List of results
        """
        try:
            filter_clauses = self._build_filters(filters) if filters else []
            
            search_body = {
                "query": {
                    "bool": {
                        "must": [
                            {
                                "match_phrase": {
                                    "content": phrase
                                }
                            }
                        ],
                        "filter": filter_clauses
                    }
                },
                "size": top_k
            }
            
            response = await self.client.search(
                index=self.index_name,
                body=search_body
            )
            
            results = []
            for hit in response['hits']['hits']:
                results.append({
                    'chunk_id': hit['_id'],
                    'content': hit['_source']['content'],
                    'metadata': hit['_source'],
                    'score': hit['_score']
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Error in phrase search: {e}")
            return []
    
    async def delete_chunk(self, chunk_id: str) -> bool:
        """
        Delete a chunk from the index
        
        Args:
            chunk_id: Chunk ID to delete
            
        Returns:
            True if successful
        """
        try:
            await self.client.delete(
                index=self.index_name,
                id=chunk_id
            )
            logger.debug(f"Deleted chunk {chunk_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting chunk {chunk_id}: {e}")
            return False
    
    async def delete_document(self, document_id: str) -> bool:
        """
        Delete all chunks for a document
        
        Args:
            document_id: Document ID
            
        Returns:
            True if successful
        """
        try:
            await self.client.delete_by_query(
                index=self.index_name,
                body={
                    "query": {
                        "term": {"document_id": document_id}
                    }
                }
            )
            logger.info(f"Deleted all chunks for document {document_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document chunks: {e}")
            return False
    
    def _build_filters(self, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Build Elasticsearch filter clauses
        Implements FR-12: Permission filtering
        
        Args:
            filters: Filter dictionary
            
        Returns:
            List of filter clauses
        """
        filter_clauses = []
        
        if "access_level" in filters:
            filter_clauses.append({
                "term": {"access_level": filters["access_level"]}
            })
        
        if "source_system" in filters:
            filter_clauses.append({
                "term": {"source_system": filters["source_system"]}
            })
        
        if "doc_type" in filters:
            filter_clauses.append({
                "term": {"doc_type": filters["doc_type"]}
            })
        
        if "author" in filters:
            filter_clauses.append({
                "term": {"author": filters["author"]}
            })
        
        # Support multiple values with $in
        if "access_levels" in filters:
            filter_clauses.append({
                "terms": {"access_level": filters["access_levels"]}
            })
        
        return filter_clauses
    
    async def get_stats(self) -> Dict[str, Any]:
        """
        Get keyword store statistics
        
        Returns:
            Statistics dictionary
        """
        try:
            stats = await self.client.indices.stats(index=self.index_name)
            count = await self.client.count(index=self.index_name)
            
            return {
                "total_documents": count['count'],
                "index_name": self.index_name,
                "index_size_bytes": stats['indices'][self.index_name]['total']['store']['size_in_bytes']
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    async def refresh(self):
        """Refresh index to make recent changes searchable"""
        try:
            await self.client.indices.refresh(index=self.index_name)
        except Exception as e:
            logger.error(f"Error refreshing index: {e}")
    
    async def close(self):
        """Close Elasticsearch connection"""
        await self.client.close()