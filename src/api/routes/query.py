# /src/api/routes/query.py
"""
Query API routes
Implements FR-10: Natural language query input
"""
from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List
import logging
import uuid
from datetime import datetime

from src.api.models import (
    QueryRequest, QueryResponse, QueryHistoryResponse,
    CitationResponse
)
from src.security.auth import get_current_active_user, get_user_permissions
from src.security.audit import AuditLogger
from src.security.rate_limiter import rate_limit_dependency
from src.utils.db import get_db_dependency
from src.models import User, Query as DBQuery
from src.query.orchestrator import QueryOrchestrator

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize query orchestrator
_orchestrator: QueryOrchestrator = None


def get_orchestrator() -> QueryOrchestrator:
    """Get or create query orchestrator"""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = QueryOrchestrator(use_hybrid=True)
    return _orchestrator


@router.post("/ask", response_model=QueryResponse)
async def ask_question(
    request: Request,
    query_request: QueryRequest,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db_dependency),
    _rate_limit: bool = Depends(rate_limit_dependency)
):
    """
    Submit a natural language query
    Implements FR-10, FR-11, FR-12, FR-13, FR-14, FR-15
    
    **Authentication Required**
    
    The system will:
    1. Retrieve relevant documents based on your access level
    2. Generate an answer with source citations
    3. Provide confidence score and metadata
    
    **Query Strategies:**
    - `hybrid`: Combines semantic and keyword search (recommended)
    - `vector_only`: Pure semantic search
    - `keyword_only`: Pure keyword/BM25 search
    """
    try:
        # Get user permissions for filtering (FR-12)
        user_permissions = get_user_permissions(current_user)
        
        # Get orchestrator
        orchestrator = get_orchestrator()
        
        # Process query (FR-10, FR-11, FR-12, FR-13, FR-14, FR-15)
        response = await orchestrator.query(
            query_text=query_request.query,
            user_permissions=user_permissions,
            top_k=query_request.top_k,
            strategy=query_request.strategy,
            expand_query=query_request.expand_query
        )
        
        # Store query in database
        db_query = DBQuery(
            id=str(uuid.uuid4()),
            user_id=current_user.id,
            query_text=query_request.query,
            answer=response["answer"],
            confidence=response["confidence"],
            has_sufficient_context=response["has_sufficient_context"],
            retrieved_chunk_ids=[c["chunk_id"] for c in response["citations"]],
            citation_count=len(response["citations"]),
            retrieval_time_ms=response["metadata"].get("retrieval_time_ms"),
            generation_time_ms=response["metadata"].get("generation_time_ms"),
            total_time_ms=response["metadata"].get("total_time_ms"),
            tokens_used=response["metadata"].get("tokens_used"),
            created_at=datetime.utcnow()
        )
        db.add(db_query)
        await db.commit()
        
        # Audit log (FR-20)
        await AuditLogger.log_query(
            db=db,
            user=current_user,
            query_text=query_request.query,
            response=response,
            request=request
        )
        
        # Format response
        return QueryResponse(
            query=response["query"],
            answer=response["answer"],
            citations=[CitationResponse(**c) for c in response["citations"]],
            confidence=response["confidence"],
            has_sufficient_context=response["has_sufficient_context"],
            is_reliable=response["is_reliable"],
            metadata=response["metadata"]
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        
        # Log error
        await AuditLogger.log_error(
            db=db,
            error_type="query_error",
            error_message=str(e),
            user=current_user,
            details={"query": query_request.query},
            request=request
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@router.get("/history", response_model=List[QueryHistoryResponse])
async def get_query_history(
    limit: int = 50,
    offset: int = 0,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Get query history for current user
    
    Returns recent queries with their results.
    """
    try:
        result = await db.execute(
            select(DBQuery)
            .where(DBQuery.user_id == current_user.id)
            .order_by(DBQuery.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        
        queries = result.scalars().all()
        
        return [QueryHistoryResponse.from_orm(q) for q in queries]
        
    except Exception as e:
        logger.error(f"Error getting query history: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving query history"
        )


@router.get("/history/{query_id}", response_model=QueryResponse)
async def get_query_by_id(
    query_id: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Get specific query by ID
    
    Returns full query details including citations.
    """
    try:
        result = await db.execute(
            select(DBQuery)
            .where(DBQuery.id == query_id)
            .where(DBQuery.user_id == current_user.id)
        )
        
        query = result.scalar_one_or_none()
        
        if not query:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Query not found"
            )
        
        # Reconstruct response
        # Note: Citations aren't stored in detail, would need to re-query
        return QueryResponse(
            query=query.query_text,
            answer=query.answer or "",
            citations=[],  # Would need to reconstruct or store separately
            confidence=query.confidence or 0.0,
            has_sufficient_context=query.has_sufficient_context,
            is_reliable=query.confidence > 0.5 if query.confidence else False,
            metadata={
                "total_time_ms": query.total_time_ms,
                "tokens_used": query.tokens_used
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting query: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving query"
        )


@router.post("/feedback/{query_id}")
async def submit_feedback(
    query_id: str,
    feedback: str,
    comment: str = None,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Submit feedback for a query
    
    **Feedback values:** positive, negative, neutral
    """
    try:
        # Validate feedback
        if feedback not in ["positive", "negative", "neutral"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid feedback value"
            )
        
        # Get query
        result = await db.execute(
            select(DBQuery)
            .where(DBQuery.id == query_id)
            .where(DBQuery.user_id == current_user.id)
        )
        
        query = result.scalar_one_or_none()
        
        if not query:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Query not found"
            )
        
        # Update feedback
        query.user_feedback = feedback
        query.feedback_comment = comment
        await db.commit()
        
        return {"message": "Feedback submitted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting feedback: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error submitting feedback"
        )


@router.get("/stats")
async def get_query_stats(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Get query statistics for current user
    
    Returns query counts, average confidence, etc.
    """
    try:
        # Total queries
        total_result = await db.execute(
            select(func.count())
            .select_from(DBQuery)
            .where(DBQuery.user_id == current_user.id)
        )
        total_queries = total_result.scalar()
        
        # Average confidence
        conf_result = await db.execute(
            select(func.avg(DBQuery.confidence))
            .where(DBQuery.user_id == current_user.id)
            .where(DBQuery.confidence.isnot(None))
        )
        avg_confidence = conf_result.scalar() or 0.0
        
        # Queries today
        today_result = await db.execute(
            select(func.count())
            .select_from(DBQuery)
            .where(DBQuery.user_id == current_user.id)
            .where(func.date(DBQuery.created_at) == func.current_date())
        )
        queries_today = today_result.scalar()
        
        return {
            "total_queries": total_queries,
            "queries_today": queries_today,
            "average_confidence": round(float(avg_confidence), 2),
        }
        
    except Exception as e:
        logger.error(f"Error getting query stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving statistics"
        )