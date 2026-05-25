"""
Comprehensive integration tests for Phase 2
Tests all data pipeline components
"""
import pytest
import asyncio
from datetime import datetime
from pathlib import Path

# Import all Phase 2 components
from src.ingestion.base import Document, DocumentType
from src.ingestion.pdf import PDFDataSource
from src.processing.chunker import DocumentChunker
from src.processing.metadata import MetadataEnricher, ContentCleaner, DocumentHasher
from src.processing.versioning import VersionManager
from src.indexing.vector_store import VectorStore
from src.indexing.keyword_store import KeywordStore
from src.indexing.hybrid_search import HybridRetriever
from src.utils.db import get_db_session
from src.models import Document as DBDocument


class TestMetadataProcessing:
    """Test metadata enrichment and content cleaning"""
    
    def test_content_cleaner(self):
        """Test ContentCleaner"""
        cleaner = ContentCleaner()
        
        # Create document with messy content
        doc = Document(
            id="test_1",
            content="Test   with   excessive    spaces\n\n\n\nand lines",
            source_system="test",
            source_id="1",
            title="Test",
            doc_type=DocumentType.TEXT
        )
        
        cleaned = cleaner.clean_document(doc)
        
        # Check whitespace normalized
        assert "   " not in cleaned.content
        assert "\n\n\n" not in cleaned.content
    
    def test_metadata_enricher(self):
        """Test MetadataEnricher"""
        enricher = MetadataEnricher()
        
        doc = Document(
            id="test_1",
            content="Python is a great programming language. It's used for AI and ML.",
            source_system="test",
            source_id="1",
            title="About Python",
            doc_type=DocumentType.CODE
        )
        
        enriched = enricher.enrich_document(doc)
        
        # Check metadata added
        assert 'keywords' in enriched.metadata
        assert 'statistics' in enriched.metadata
        assert 'quality_score' in enriched.metadata
        
        # Check keywords extracted
        keywords = enriched.metadata['keywords']
        assert len(keywords) > 0
        assert any('python' in kw.lower() for kw in keywords)
        
        # Check stats calculated
        stats = enriched.metadata['statistics']
        assert stats['word_count'] > 0
        assert stats['char_count'] > 0
    
    def test_language_detection(self):
        """Test programming language detection"""
        enricher = MetadataEnricher()
        
        # Python code
        py_doc = Document(
            id="test_py",
            content="def hello():\n    print('Hello')\n\nimport numpy",
            source_system="test",
            source_id="test.py",
            title="test.py",
            doc_type=DocumentType.CODE
        )
        
        enriched = enricher.enrich_document(py_doc)
        assert enriched.metadata.get('language') == 'python'
    
    def test_document_hasher(self):
        """Test DocumentHasher"""
        doc1 = Document(
            id="test_1",
            content="Original content",
            source_system="test",
            source_id="1",
            title="Test",
            doc_type=DocumentType.TEXT,
            author="Alice"
        )
        
        doc2 = Document(
            id="test_1",
            content="Modified content",
            source_system="test",
            source_id="1",
            title="Test",
            doc_type=DocumentType.TEXT,
            author="Alice"
        )
        
        # Calculate checksums
        doc1.checksum = DocumentHasher.calculate_checksum(doc1)
        doc2.checksum = DocumentHasher.calculate_checksum(doc2)
        
        # Check different content = different checksum
        assert doc1.checksum != doc2.checksum
        
        # Check change detection
        assert DocumentHasher.has_content_changed(doc1, doc2)


@pytest.mark.asyncio
class TestVersioning:
    """Test versioning system"""
    
    async def test_version_creation(self):
        """Test creating document versions"""
        session = await get_db_session()
        version_manager = VersionManager(session)
        
        # Create initial document
        original = DBDocument(
            id="test_doc",
            data_source_id="test_source",
            source_id="1",
            title="Original Title",
            doc_type=DocumentType.TEXT,
            content_hash="hash1",
            checksum="check1",
            version=1
        )
        
        session.add(original)
        await session.commit()
        
        # Create updated content
        updated_content = Document(
            id="test_doc",
            content="Updated content",
            source_system="test",
            source_id="1",
            title="Updated Title",
            doc_type=DocumentType.TEXT,
            checksum="check2"
        )
        
        # Create new version
        new_version = await version_manager.create_new_version(
            original, updated_content
        )
        
        assert new_version.version == 2
        assert new_version.parent_version_id == original.id
        assert new_version.title == "Updated Title"
        
        await session.close()
    
    async def test_version_history(self):
        """Test retrieving version history"""
        session = await get_db_session()
        version_manager = VersionManager(session)
        
        # Should get all versions
        versions = await version_manager.get_version_history("test_doc")
        assert len(versions) >= 2
        
        await session.close()


@pytest.mark.asyncio
class TestVectorStore:
    """Test vector indexing"""
    
    async def test_add_and_search(self):
        """Test adding chunks and searching"""
        vector_store = VectorStore()
        
        # Create test chunks
        from src.processing.chunker import Chunk
        
        chunks = [
            Chunk(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Machine learning is a subset of artificial intelligence.",
                chunk_index=0,
                source_system="test",
                source_id="1",
                doc_type=DocumentType.TEXT,
                author="Test",
                created_at=datetime.utcnow(),
                modified_at=datetime.utcnow(),
                access_level="internal",
                start_char=0,
                end_char=100,
                metadata={}
            ),
            Chunk(
                chunk_id="chunk_2",
                document_id="doc_1",
                content="Deep learning uses neural networks for pattern recognition.",
                chunk_index=1,
                source_system="test",
                source_id="1",
                doc_type=DocumentType.TEXT,
                author="Test",
                created_at=datetime.utcnow(),
                modified_at=datetime.utcnow(),
                access_level="internal",
                start_char=100,
                end_char=200,
                metadata={}
            )
        ]
        
        # Add chunks
        success = await vector_store.add_chunks(chunks)
        assert success
        
        # Search
        results = await vector_store.search("artificial intelligence", top_k=2)
        
        assert len(results) > 0
        assert results[0]['content'] is not None
        assert 'score' in results[0]
    
    async def test_permission_filtering(self):
        """Test permission-based filtering"""
        vector_store = VectorStore()
        
        # Search with filter
        results = await vector_store.search(
            query="test",
            top_k=5,
            filters={"access_level": "internal"}
        )
        
        # All results should match filter
        for result in results:
            assert result['metadata']['access_level'] == 'internal'


@pytest.mark.asyncio
class TestKeywordStore:
    """Test keyword indexing"""
    
    async def test_initialize(self):
        """Test Elasticsearch index initialization"""
        keyword_store = KeywordStore()
        await keyword_store.initialize()
        
        # Check index exists
        exists = await keyword_store.client.indices.exists(
            index=keyword_store.index_name
        )
        assert exists
    
    async def test_bulk_indexing(self):
        """Test bulk indexing"""
        keyword_store = KeywordStore()
        
        from src.processing.chunker import Chunk
        
        chunks = [
            Chunk(
                chunk_id=f"kw_chunk_{i}",
                document_id="doc_kw",
                content=f"Test content number {i}",
                chunk_index=i,
                source_system="test",
                source_id="kw",
                doc_type=DocumentType.TEXT,
                author="Test",
                created_at=datetime.utcnow(),
                modified_at=datetime.utcnow(),
                access_level="internal",
                start_char=i*100,
                end_char=(i+1)*100,
                metadata={}
            )
            for i in range(10)
        ]
        
        success = await keyword_store.index_chunks_bulk(chunks)
        assert success
        
        # Refresh index
        await keyword_store.refresh()
        
        # Search
        results = await keyword_store.search("test content", top_k=5)
        assert len(results) > 0
    
    async def test_phrase_search(self):
        """Test exact phrase matching"""
        keyword_store = KeywordStore()
        
        results = await keyword_store.search_phrase(
            phrase="test content",
            top_k=3
        )
        
        # Results should contain the phrase
        for result in results:
            assert "test content" in result['content'].lower()


@pytest.mark.asyncio
class TestHybridSearch:
    """Test hybrid retrieval"""
    
    async def test_hybrid_retrieval(self):
        """Test combining vector and keyword search"""
        vector_store = VectorStore()
        keyword_store = KeywordStore()
        
        retriever = HybridRetriever(vector_store, keyword_store, alpha=0.5)
        
        results = await retriever.retrieve(
            query="machine learning",
            top_k=5
        )
        
        # Check results have all required fields
        assert len(results) > 0
        for result in results:
            assert 'chunk_id' in result
            assert 'content' in result
            assert 'final_score' in result
            assert 'vector_score' in result
            assert 'keyword_score' in result
    
    async def test_search_strategies(self):
        """Test different search strategies"""
        retriever = HybridRetriever(alpha=0.5)
        
        # Hybrid
        hybrid_results = await retriever.retrieve(
            query="test query",
            top_k=5,
            strategy="hybrid"
        )
        
        # Vector only
        vector_results = await retriever.retrieve(
            query="test query",
            top_k=5,
            strategy="vector_only"
        )
        
        # Keyword only
        keyword_results = await retriever.retrieve(
            query="test query",
            top_k=5,
            strategy="keyword_only"
        )
        
        # All should return results
        assert len(hybrid_results) > 0
        assert len(vector_results) > 0
        assert len(keyword_results) > 0
    
    async def test_alpha_adjustment(self):
        """Test alpha parameter adjustment"""
        retriever = HybridRetriever(alpha=0.5)
        
        # Change alpha
        retriever.set_alpha(0.8)
        assert retriever.alpha == 0.8
        
        # Test invalid alpha
        with pytest.raises(ValueError):
            retriever.set_alpha(1.5)


@pytest.mark.asyncio
class TestEndToEndPipeline:
    """Test complete data pipeline"""
    
    async def test_full_pipeline(self):
        """Test complete flow from ingestion to retrieval"""
        
        # 1. Create test document
        doc = Document(
            id="e2e_test",
            content="Python is widely used for data science and machine learning applications.",
            source_system="test",
            source_id="e2e",
            title="Python for ML",
            doc_type=DocumentType.TEXT,
            author="Tester",
            created_at=datetime.utcnow(),
            modified_at=datetime.utcnow()
        )
        
        # 2. Clean and enrich
        cleaner = ContentCleaner()
        enricher = MetadataEnricher()
        
        doc = cleaner.clean_document(doc)
        doc = enricher.enrich_document(doc)
        
        assert 'keywords' in doc.metadata
        assert 'quality_score' in doc.metadata
        
        # 3. Chunk
        chunker = DocumentChunker()
        chunks = chunker.chunk_document(doc)
        
        assert len(chunks) > 0
        
        # 4. Index in both stores
        vector_store = VectorStore()
        keyword_store = KeywordStore()
        
        await vector_store.add_chunks(chunks)
        await keyword_store.index_chunks_bulk(chunks)
        await keyword_store.refresh()
        
        # 5. Hybrid search
        retriever = HybridRetriever(vector_store, keyword_store)
        
        results = await retriever.retrieve(
            query="python machine learning",
            top_k=5
        )
        
        assert len(results) > 0
        
        # Should find our document
        found = any('python' in r['content'].lower() for r in results)
        assert found


def run_tests():
    """Run all Phase 2 tests"""
    pytest.main([__file__, "-v", "--tb=short"])


if __name__ == "__main__":
    run_tests()