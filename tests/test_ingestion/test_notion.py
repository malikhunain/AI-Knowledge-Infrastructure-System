import asyncio
from src.ingestion.notion import NotionDataSource

async def test():
    source = NotionDataSource("test", {"api_key": "secret_xxx"})
    
    valid = await source.validate_credentials()
    print(f"Credentials valid: {valid}")
    
    if valid:
        await source.connect()
        docs = await source.fetch_all()
        print(f"Found {len(docs)} documents")
        await source.disconnect()

asyncio.run(test())