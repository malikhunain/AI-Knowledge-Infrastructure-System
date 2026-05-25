# /src/api/routes/auth.py
"""
Authentication routes
Login, logout, token management
"""
from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.ext.asyncio import AsyncSession
import logging

from src.api.models import LoginRequest, LoginResponse, UserResponse, TokenResponse
from src.security.auth import AuthService, get_current_user
from src.security.audit import AuditLogger
from src.utils.db import get_db_dependency
from src.models import User

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/login", response_model=LoginResponse)
async def login(
    request: Request,
    login_data: LoginRequest,
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Login with email and password
    
    Returns JWT access token on success.
    """
    try:
        # Authenticate user
        user = await AuthService.authenticate_user(
            email=login_data.email,
            password=login_data.password,
            db=db
        )
        
        if not user:
            # Log failed login attempt
            await AuditLogger.log_login(
                db=db,
                user=None,
                status="failure",
                request=request
            )
            
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        
        # Create access token
        access_token = AuthService.create_access_token(
            data={"sub": user.id, "email": user.email, "role": user.role.value}
        )
        
        # Log successful login
        await AuditLogger.log_login(
            db=db,
            user=user,
            status="success",
            request=request
        )
        
        return LoginResponse(
            access_token=access_token,
            token_type="bearer",
            user=UserResponse.from_orm(user)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Login error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Login failed"
        )


@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Refresh access token
    
    Requires valid existing token.
    """
    try:
        # Create new token
        access_token = AuthService.create_access_token(
            data={
                "sub": current_user.id,
                "email": current_user.email,
                "role": current_user.role.value
            }
        )
        
        return TokenResponse(
            access_token=access_token,
            token_type="bearer"
        )
        
    except Exception as e:
        logger.error(f"Token refresh error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Token refresh failed"
        )


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(
    current_user: User = Depends(get_current_user)
):
    """
    Get current user information
    
    Returns user details from JWT token.
    """
    return UserResponse.from_orm(current_user)


@router.post("/logout")
async def logout(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_dependency)
):
    """
    Logout current user
    
    Note: JWT tokens remain valid until expiration.
    Client should discard the token.
    """
    try:
        # Audit log
        await AuditLogger.log_event(
            db=db,
            event_type="authentication",
            action="logout",
            user=current_user,
            status="success",
            request=request
        )
        
        return {"message": "Logged out successfully"}
        
    except Exception as e:
        logger.error(f"Logout error: {e}")
        return {"message": "Logout completed (with errors)"}