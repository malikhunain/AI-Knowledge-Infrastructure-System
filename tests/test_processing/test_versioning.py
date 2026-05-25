from src.processing.versioning import VersionManager
from src.utils.db import get_db_session

session = await get_db_session()
version_manager = VersionManager(session)

# Get version history
versions = await version_manager.get_version_history("doc_id")
print(f"Document has {len(versions)} versions")

# Get specific version
v2 = await version_manager.get_document_version("doc_id", version=2)

# Get diff between versions
diff = await version_manager.get_version_diff("doc_id", 1, 2)
print(f"Changes: {diff['changes']}")

await session.close()