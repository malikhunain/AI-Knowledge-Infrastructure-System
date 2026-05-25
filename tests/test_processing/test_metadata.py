from src.processing.metadata import MetadataEnricher, ContentCleaner
from src.ingestion.base import Document, DocumentType

# Create test document
doc = Document(
    id="test_1",
    content="Python is a great programming language for AI.",
    source_system="test",
    source_id="test_1",
    title="Test Document",
    doc_type=DocumentType.CODE
)

# Clean and enrich
cleaner = ContentCleaner()
enricher = MetadataEnricher()

doc = cleaner.clean_document(doc)
doc = enricher.enrich_document(doc)

print(f"Keywords: {doc.metadata['keywords']}")
print(f"Language: {doc.metadata.get('language')}")
print(f"Quality: {doc.metadata['quality_score']}")