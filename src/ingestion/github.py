# /src/ingestion/github.py
"""
GitHub repository connector
Implements FR-1: Source connectivity for GitHub
"""
from typing import List, Dict, Any
from datetime import datetime
from github import Github, GithubException
import hashlib
import logging
import base64

from src.ingestion.base import BaseDataSource, Document, DocumentType

logger = logging.getLogger(__name__)


class GitHubDataSource(BaseDataSource):
    """
    GitHub repository connector for AKIS
    Fetches code files, READMEs, and documentation
    """
    
    def __init__(self, source_id: str, config: Dict[str, Any]):
        """
        Initialize GitHub connector
        
        Config keys:
            - token: GitHub personal access token
            - repositories: List of repo names (format: "owner/repo")
            - branches: Optional list of branches to sync (default: ["main", "master"])
            - file_patterns: Optional list of patterns to include (e.g., ["*.py", "*.md"])
            - exclude_patterns: Optional list of patterns to exclude
            - max_file_size: Maximum file size in bytes (default: 1MB)
        """
        super().__init__(source_id, config)
        self.token = config.get("token")
        self.repositories = config.get("repositories", [])
        self.branches = config.get("branches", ["main", "master"])
        self.file_patterns = config.get("file_patterns", [])
        self.exclude_patterns = config.get("exclude_patterns", [".git", "node_modules", "__pycache__"])
        self.max_file_size = config.get("max_file_size", 1024 * 1024)  # 1MB default
        self.client = None
    
    async def connect(self) -> bool:
        """Establish connection to GitHub"""
        try:
            self.client = Github(self.token)
            # Test connection
            user = self.client.get_user()
            logger.info(f"Connected to GitHub as {user.login}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to GitHub: {e}")
            return False
    
    async def disconnect(self):
        """Close GitHub connection"""
        if self.client:
            self.client.close()
            self.client = None
    
    async def validate_credentials(self) -> bool:
        """Validate GitHub token"""
        try:
            if not self.client:
                self.client = Github(self.token)
            
            # Test authentication
            self.client.get_user()
            return True
        except Exception as e:
            logger.error(f"GitHub credentials validation failed: {e}")
            return False
    
    async def fetch_all(self) -> List[Document]:
        """
        Fetch all files from configured repositories
        Implements FR-1: Full sync
        """
        documents = []
        
        try:
            for repo_name in self.repositories:
                repo_docs = await self._fetch_repository(repo_name)
                documents.extend(repo_docs)
            
            logger.info(f"Fetched {len(documents)} documents from GitHub")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching from GitHub: {e}")
            return documents
    
    async def fetch_updated(self, since: datetime) -> List[Document]:
        """
        Fetch files modified since given timestamp
        Implements FR-2: Incremental sync
        """
        documents = []
        
        try:
            for repo_name in self.repositories:
                repo_docs = await self._fetch_repository(repo_name, since=since)
                documents.extend(repo_docs)
            
            logger.info(f"Fetched {len(documents)} updated documents from GitHub since {since}")
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching updated documents from GitHub: {e}")
            return documents
    
    async def fetch_deleted(self, since: datetime) -> List[str]:
        """
        Detect deleted files
        Note: Limited support - requires comparing commits
        """
        # GitHub API doesn't provide direct deletion detection
        # Would require commit-by-commit comparison
        logger.warning("GitHub deletion detection not fully implemented")
        return []
    
    async def _fetch_repository(self, repo_name: str, since: datetime = None) -> List[Document]:
        """Fetch documents from a single repository"""
        documents = []
        
        try:
            repo = self.client.get_repo(repo_name)
            
            # Try each configured branch
            for branch_name in self.branches:
                try:
                    branch = repo.get_branch(branch_name)
                    branch_docs = await self._fetch_branch(repo, branch_name, since)
                    documents.extend(branch_docs)
                    break  # Successfully fetched from this branch
                except GithubException as e:
                    if e.status == 404:
                        logger.debug(f"Branch {branch_name} not found in {repo_name}")
                        continue
                    raise
            
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching repository {repo_name}: {e}")
            return documents
    
    async def _fetch_branch(self, repo, branch_name: str, since: datetime = None) -> List[Document]:
        """Fetch documents from a specific branch"""
        documents = []
        
        try:
            # Get tree for branch
            branch = repo.get_branch(branch_name)
            tree = repo.get_git_tree(branch.commit.sha, recursive=True)
            
            for item in tree.tree:
                # Skip directories
                if item.type != "blob":
                    continue
                
                # Check exclusions
                if self._should_exclude(item.path):
                    continue
                
                # Check file patterns if specified
                if self.file_patterns and not self._matches_patterns(item.path):
                    continue
                
                # Check file size
                if item.size > self.max_file_size:
                    logger.debug(f"Skipping {item.path}: file too large ({item.size} bytes)")
                    continue
                
                # Fetch file content
                try:
                    file_content = repo.get_contents(item.path, ref=branch_name)
                    
                    # Check modification time if doing incremental sync
                    if since:
                        # Get latest commit for this file
                        commits = repo.get_commits(path=item.path, since=since)
                        if commits.totalCount == 0:
                            continue  # No changes since 'since'
                    
                    doc = await self._convert_file_to_document(
                        repo, file_content, branch_name
                    )
                    if doc:
                        documents.append(doc)
                        
                except GithubException as e:
                    if e.status == 403:
                        logger.warning(f"Rate limit or access denied for {item.path}")
                        break  # Stop processing this branch
                    logger.warning(f"Error fetching {item.path}: {e}")
                    continue
            
            return documents
            
        except Exception as e:
            logger.error(f"Error fetching branch {branch_name}: {e}")
            return documents
    
    async def _convert_file_to_document(self, repo, file_content, branch_name: str) -> Document:
        """Convert GitHub file to AKIS Document"""
        try:
            # Decode content
            if file_content.encoding == "base64":
                content = base64.b64decode(file_content.content).decode('utf-8', errors='ignore')
            else:
                content = file_content.decoded_content.decode('utf-8', errors='ignore')
            
            # Determine document type
            doc_type = self._determine_doc_type(file_content.path)
            
            # Get file metadata
            file_path = file_content.path
            file_url = file_content.html_url
            
            # Get latest commit for this file
            commits = repo.get_commits(path=file_path, sha=branch_name)
            latest_commit = commits[0] if commits.totalCount > 0 else None
            
            if latest_commit:
                modified_time = latest_commit.commit.author.date
                author = latest_commit.commit.author.name
            else:
                modified_time = datetime.utcnow()
                author = None
            
            # Calculate checksum
            checksum = hashlib.md5(content.encode()).hexdigest()
            
            # Generate document ID
            doc_id = f"github_{repo.full_name}_{file_content.sha}"
            
            return Document(
                id=doc_id,
                content=content,
                source_system="github",
                source_id=file_content.sha,
                title=file_path,
                doc_type=doc_type,
                author=author,
                created_at=repo.created_at,
                modified_at=modified_time,
                access_level="internal",
                url=file_url,
                checksum=checksum,
                metadata={
                    "repository": repo.full_name,
                    "branch": branch_name,
                    "file_path": file_path,
                    "file_size": file_content.size,
                    "sha": file_content.sha,
                    "last_commit_sha": latest_commit.sha if latest_commit else None
                }
            )
            
        except Exception as e:
            logger.error(f"Error converting GitHub file to document: {e}")
            return None
    
    def _determine_doc_type(self, file_path: str) -> DocumentType:
        """Determine document type from file extension"""
        ext = file_path.lower().split('.')[-1] if '.' in file_path else ''
        
        code_extensions = [
            'py', 'js', 'ts', 'java', 'cpp', 'c', 'h', 'cs', 'go', 
            'rb', 'php', 'swift', 'kt', 'rs', 'scala', 'sh', 'bash'
        ]
        
        if ext in code_extensions:
            return DocumentType.CODE
        elif ext == 'md':
            return DocumentType.MARKDOWN
        elif ext in ['html', 'htm']:
            return DocumentType.HTML
        else:
            return DocumentType.TEXT
    
    def _should_exclude(self, path: str) -> bool:
        """Check if path matches exclusion patterns"""
        for pattern in self.exclude_patterns:
            if pattern in path:
                return True
        return False
    
    def _matches_patterns(self, path: str) -> bool:
        """Check if path matches inclusion patterns"""
        if not self.file_patterns:
            return True
        
        for pattern in self.file_patterns:
            if pattern.startswith('*.'):
                ext = pattern[2:]
                if path.endswith(f'.{ext}'):
                    return True
            elif pattern in path:
                return True
        
        return False