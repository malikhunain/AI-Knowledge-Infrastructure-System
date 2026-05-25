# /src/api/routes/admin.py
"""
Admin API routes
Requires admin role
"""
from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List
import logging
import uuid

from src.api.models import (
    UserCreate, UserUpdate, UserResponse,
    DataSourceCreate, DataSourceUpdate, DataSourceResponse,
    SyncRequest, SyncResponse, StatsResponse
)
from src.security.auth import get_admin_user, AuthService
from src.security.audit import AuditLogger
from src.utils.db import get_db_dependency
from src.models import User, DataSource, Document, Chunk, Query as DBQuery
from src.ingestion.scheduler import sync_data_source

logger = logging.getLogger(__name__)

router = APIRouter()


# ============================================================================
# User Management
# ============================================================================

@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def create_user(
    request: Request,
    user_data: UserCreate,
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Create a new user (Admin only)
    
    Creates a new user with hashed password and specified role.
    """
    try:
        # Check if user already exists
        result = await db.execute(
            select(User).where(User.email == user_data.email)
        )
        if result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="User with this email already exists"
            )
        
        # Create user
        new_user = User(
            id=str(uuid.uuid4()),
            email=user_data.email,
            username=user_data.username,
            hashed_password=AuthService.hash_password(user_data.password),
            role=user_data.role,
            access_level=user_data.access_level,
            is_active=True
        )
        
        db.add(new_user)
        await db.commit()
        await db.refresh(new_user)
        
        # Audit log
        await AuditLogger.log_user_management(
            db=db,
            admin_user=admin_user,
            action="create",
            target_user_id=new_user.id,
            details={"email": new_user.email, "role": new_user.role.value},
            request=request
        )
        
        return UserResponse.from_orm(new_user)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating user: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error creating user"
        )


@router.get("/users", response_model=List[UserResponse])
async def list_users(
    limit: int = 100,
    offset: int = 0,
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    List all users (Admin only)
    """
    try:
        result = await db.execute(
            select(User)
            .order_by(User.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        
        users = result.scalars().all()
        return [UserResponse.from_orm(u) for u in users]
        
    except Exception as e:
        logger.error(f"Error listing users: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving users"
        )


@router.patch("/users/{user_id}", response_model=UserResponse)
async def update_user(
    request: Request,
    user_id: str,
    user_data: UserUpdate,
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Update user (Admin only)
    """
    try:
        # Get user
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        # Update fields
        update_data = user_data.dict(exclude_unset=True)
        for field, value in update_data.items():
            setattr(user, field, value)
        
        await db.commit()
        await db.refresh(user)
        
        # Audit log
        await AuditLogger.log_user_management(
            db=db,
            admin_user=admin_user,
            action="update",
            target_user_id=user.id,
            details=update_data,
            request=request
        )
        
        return UserResponse.from_orm(user)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating user: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error updating user"
        )


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    request: Request,
    user_id: str,
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Delete user (Admin only)
    """
    try:
        # Get user
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        # Don't allow deleting self
        if user.id == admin_user.id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot delete your own account"
            )
        
        # Delete user
        await db.delete(user)
        await db.commit()
        
        # Audit log
        await AuditLogger.log_user_management(
            db=db,
            admin_user=admin_user,
            action="delete",
            target_user_id=user_id,
            details={"email": user.email},
            request=request
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting user: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error deleting user"
        )


# ============================================================================
# Data Source Management
# ============================================================================

@router.post("/sources", response_model=DataSourceResponse, status_code=status.HTTP_201_CREATED)
async def create_data_source(
    request: Request,
    source_data: DataSourceCreate,
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Create a new data source (Admin only)
    
    Configures a new data source for ingestion.
    """
    try:
        # Create data source
        data_source = DataSource(
            id=str(uuid.uuid4()),
            name=source_data.name,
            source_type=source_data.source_type,
            config=source_data.config,
            sync_enabled=source_data.sync_enabled,
            sync_schedule=source_data.sync_schedule,
            is_active=True,
            status="pending",
            created_by=admin_user.id
        )
        
        db.add(data_source)
        await db.commit()
        await db.refresh(data_source)
        
        # Audit log
        await AuditLogger.log_data_source_action(
            db=db,
            user=admin_user,
            action="create",
            data_source_id=data_source.id,
            details={"name": data_source.name, "type": data_source.source_type.value},
            request=request
        )
        
        return DataSourceResponse.from_orm(data_source)
        
    except Exception as e:
        logger.error(f"Error creating data source: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error creating data source"
        )


@router.get("/sources", response_model=List[DataSourceResponse])
async def list_data_sources(
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    List all data sources (Admin only)
    """
    try:
        result = await db.execute(
            select(DataSource).order_by(DataSource.created_at.desc())
        )
        
        sources = result.scalars().all()
        return [DataSourceResponse.from_orm(s) for s in sources]
        
    except Exception as e:
        logger.error(f"Error listing data sources: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving data sources"
        )


@router.post("/sources/{source_id}/sync", response_model=SyncResponse)
async def trigger_sync(
    request: Request,
    source_id: str,
    sync_request: SyncRequest,
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Trigger manual sync for data source (Admin only)
    """
    try:
        # Get data source
        result = await db.execute(
            select(DataSource).where(DataSource.id == source_id)
        )
        source = result.scalar_one_or_none()
        
        if not source:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Data source not found"
            )
        
        # Trigger sync (async with Celery)
        sync_data_source.delay(source_id, incremental=sync_request.incremental)
        
        # Audit log
        await AuditLogger.log_data_source_action(
            db=db,
            user=admin_user,
            action="sync",
            data_source_id=source_id,
            details={"incremental": sync_request.incremental},
            request=request
        )
        
        return SyncResponse(
            message=f"Sync triggered for {source.name}",
            sync_id=None  # Would be set by Celery task
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error triggering sync: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error triggering sync"
        )


# ============================================================================
# System Statistics
# ============================================================================

@router.get("/stats", response_model=StatsResponse)
async def get_system_stats(
    admin_user: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Get system statistics (Admin only)
    """
    try:
        # Count documents
        doc_result = await db.execute(select(func.count()).select_from(Document))
        document_count = doc_result.scalar()
        
        # Count chunks
        chunk_result = await db.execute(select(func.count()).select_from(Chunk))
        chunk_count = chunk_result.scalar()
        
        # Count queries
        query_result = await db.execute(select(func.count()).select_from(DBQuery))
        query_count = query_result.scalar()
        
        # Count today's queries
        today_query_result = await db.execute(
            select(func.count())
            .select_from(DBQuery)
            .where(func.date(DBQuery.created_at) == func.current_date())
        )
        queries_today = today_query_result.scalar()
        
        # Count data sources
        source_result = await db.execute(select(func.count()).select_from(DataSource))
        source_count = source_result.scalar()
        
        # Count users
        user_result = await db.execute(select(func.count()).select_from(User))
        user_count = user_result.scalar()
        
        return StatsResponse(
            documents=document_count,
            chunks=chunk_count,
            queries_total=query_count,
            queries_today=queries_today,
            data_sources=source_count,
            users=user_count
        )
        
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving statistics"
        )