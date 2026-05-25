# Create test script: test_pdf.py
import asyncio
from src.ingestion.pdf import PDFDataSource

async def test():
    source = PDFDataSource("test", {"path": "./test_docs"})
    connected = await source.connect()
    print(f"Connected: {connected}")
    
    docs = await source.fetch_all()
    print(f"Found {len(docs)} documents")
    
    for doc in docs[:3]:
        print(f"- {doc.title} ({len(doc.content)} chars)")

asyncio.run(test())