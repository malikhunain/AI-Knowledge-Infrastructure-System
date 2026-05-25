# /src/security/rate_limiter.py
"""
Rate limiting middleware
Prevents abuse and ensures fair usage
"""
from typing import Dict, Optional
from datetime import datetime, timedelta
from fastapi import Request, HTTPException, status
from collections import defaultdict
import asyncio
import logging

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Token bucket rate limiter
    Implements rate limiting per user/IP
    """
    
    def __init__(
        self,
        requests_per_minute: int = 60,
        requests_per_hour: int = 1000,
        burst_size: int = 10
    ):
        """
        Initialize rate limiter
        
        Args:
            requests_per_minute: Maximum requests per minute
            requests_per_hour: Maximum requests per hour
            burst_size: Maximum burst size
        """
        self.requests_per_minute = requests_per_minute
        self.requests_per_hour = requests_per_hour
        self.burst_size = burst_size
        
        # Storage for rate limit tracking
        self.minute_buckets: Dict[str, list] = defaultdict(list)
        self.hour_buckets: Dict[str, list] = defaultdict(list)
        
        # Cleanup task
        self._cleanup_task = None
        
        logger.info(
            f"RateLimiter initialized: "
            f"{requests_per_minute}/min, {requests_per_hour}/hour"
        )
    
    def _get_client_id(self, request: Request, user_id: Optional[str] = None) -> str:
        """
        Get unique client identifier
        Prefers user_id, falls back to IP
        """
        if user_id:
            return f"user:{user_id}"
        
        # Get IP address
        if hasattr(request.client, 'host'):
            return f"ip:{request.client.host}"
        
        return "unknown"
    
    def _cleanup_old_requests(self):
        """Remove old request timestamps"""
        now = datetime.utcnow()
        
        # Cleanup minute buckets (older than 1 minute)
        minute_cutoff = now - timedelta(minutes=1)
        for client_id in list(self.minute_buckets.keys()):
            self.minute_buckets[client_id] = [
                ts for ts in self.minute_buckets[client_id]
                if ts > minute_cutoff
            ]
            if not self.minute_buckets[client_id]:
                del self.minute_buckets[client_id]
        
        # Cleanup hour buckets (older than 1 hour)
        hour_cutoff = now - timedelta(hours=1)
        for client_id in list(self.hour_buckets.keys()):
            self.hour_buckets[client_id] = [
                ts for ts in self.hour_buckets[client_id]
                if ts > hour_cutoff
            ]
            if not self.hour_buckets[client_id]:
                del self.hour_buckets[client_id]
    
    async def check_rate_limit(
        self,
        request: Request,
        user_id: Optional[str] = None
    ) -> bool:
        """
        Check if request is within rate limits
        
        Args:
            request: FastAPI request
            user_id: Optional user ID
            
        Returns:
            True if within limits
            
        Raises:
            HTTPException: If rate limit exceeded
        """
        client_id = self._get_client_id(request, user_id)
        now = datetime.utcnow()
        
        # Cleanup old requests periodically
        self._cleanup_old_requests()
        
        # Check minute limit
        minute_requests = self.minute_buckets[client_id]
        if len(minute_requests) >= self.requests_per_minute:
            logger.warning(f"Rate limit exceeded (minute): {client_id}")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded: {self.requests_per_minute} requests per minute",
                headers={"Retry-After": "60"}
            )
        
        # Check hour limit
        hour_requests = self.hour_buckets[client_id]
        if len(hour_requests) >= self.requests_per_hour:
            logger.warning(f"Rate limit exceeded (hour): {client_id}")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded: {self.requests_per_hour} requests per hour",
                headers={"Retry-After": "3600"}
            )
        
        # Check burst limit
        recent_requests = [ts for ts in minute_requests if (now - ts).seconds < 1]
        if len(recent_requests) >= self.burst_size:
            logger.warning(f"Burst limit exceeded: {client_id}")
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Burst limit exceeded: {self.burst_size} requests per second",
                headers={"Retry-After": "1"}
            )
        
        # Record request
        self.minute_buckets[client_id].append(now)
        self.hour_buckets[client_id].append(now)
        
        return True
    
    def get_rate_limit_status(
        self,
        request: Request,
        user_id: Optional[str] = None
    ) -> Dict[str, int]:
        """
        Get current rate limit status for client
        
        Args:
            request: FastAPI request
            user_id: Optional user ID
            
        Returns:
            Dictionary with current usage
        """
        client_id = self._get_client_id(request, user_id)
        
        minute_count = len(self.minute_buckets.get(client_id, []))
        hour_count = len(self.hour_buckets.get(client_id, []))
        
        return {
            "requests_this_minute": minute_count,
            "minute_limit": self.requests_per_minute,
            "minute_remaining": max(0, self.requests_per_minute - minute_count),
            "requests_this_hour": hour_count,
            "hour_limit": self.requests_per_hour,
            "hour_remaining": max(0, self.requests_per_hour - hour_count),
        }


# Global rate limiter instance
_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """Get global rate limiter instance"""
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter(
            requests_per_minute=60,
            requests_per_hour=1000,
            burst_size=10
        )
    return _rate_limiter


async def rate_limit_dependency(request: Request) -> bool:
    """
    FastAPI dependency for rate limiting
    
    Usage:
        @app.get("/endpoint", dependencies=[Depends(rate_limit_dependency)])
        async def endpoint():
            ...
    """
    limiter = get_rate_limiter()
    return await limiter.check_rate_limit(request)