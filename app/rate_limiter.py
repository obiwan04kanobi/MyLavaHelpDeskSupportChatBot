# app/rate_limiter.py
import asyncio
import time
from typing import Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class RateLimitConfig:
    """Configuration for rate limiting"""
    requests_per_minute: int = 400  # Conservative limit for Tier 1 (500 max)
    tokens_per_minute: int = 180000  # Conservative limit for Tier 1 (200k max)
    burst_size: int = 10  # Allow small bursts
    
class TokenBucketRateLimiter:
    """
    Token bucket rate limiter for OpenAI API requests
    Supports both request count and token count limiting
    """
    
    def __init__(self, config: RateLimitConfig):
        self.config = config
        
        # Request rate limiting
        self.request_tokens = config.burst_size
        self.max_request_tokens = config.burst_size
        self.request_refill_rate = config.requests_per_minute / 60.0  # per second
        self.last_request_refill = time.time()
        
        # Token rate limiting  
        self.token_tokens = config.tokens_per_minute
        self.max_token_tokens = config.tokens_per_minute
        self.token_refill_rate = config.tokens_per_minute / 60.0  # per second
        self.last_token_refill = time.time()
        
        self.lock = asyncio.Lock()
        
    async def _refill_buckets(self):
        """Refill both token buckets based on elapsed time"""
        now = time.time()
        
        # Refill request bucket
        time_passed = now - self.last_request_refill
        tokens_to_add = time_passed * self.request_refill_rate
        self.request_tokens = min(
            self.max_request_tokens, 
            self.request_tokens + tokens_to_add
        )
        self.last_request_refill = now
        
        # Refill token bucket
        time_passed = now - self.last_token_refill
        tokens_to_add = time_passed * self.token_refill_rate
        self.token_tokens = min(
            self.max_token_tokens,
            self.token_tokens + tokens_to_add
        )
        self.last_token_refill = now
    
    async def acquire(self, estimated_tokens: int = 1000) -> bool:
        """
        Acquire permission to make an API request
        
        Args:
            estimated_tokens: Estimated tokens for this request
            
        Returns:
            True if permission granted, False if rate limited
        """
        async with self.lock:
            await self._refill_buckets()
            
            # Check if we have enough tokens for both request count and token count
            if self.request_tokens >= 1 and self.token_tokens >= estimated_tokens:
                self.request_tokens -= 1
                self.token_tokens -= estimated_tokens
                logger.debug(f"Rate limit check passed. Remaining: {self.request_tokens:.1f} requests, {self.token_tokens:.1f} tokens")
                return True
            
            logger.warning(f"Rate limit hit. Available: {self.request_tokens:.1f} requests, {self.token_tokens:.1f} tokens. Needed: 1 request, {estimated_tokens} tokens")
            return False
    
    async def wait_for_capacity(self, estimated_tokens: int = 1000, max_wait: float = 60.0):
        """
        Wait until we have capacity for a request
        
        Args:
            estimated_tokens: Estimated tokens needed
            max_wait: Maximum time to wait in seconds
        """
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            if await self.acquire(estimated_tokens):
                return True
            
            # Calculate wait time based on what we need
            async with self.lock:
                await self._refill_buckets()
                
                request_wait = (1 - self.request_tokens) / self.request_refill_rate if self.request_tokens < 1 else 0
                token_wait = (estimated_tokens - self.token_tokens) / self.token_refill_rate if self.token_tokens < estimated_tokens else 0
                
                wait_time = max(request_wait, token_wait, 1.0)  # At least 1 second
                wait_time = min(wait_time, 10.0)  # At most 10 seconds per iteration
            
            logger.info(f"Rate limited. Waiting {wait_time:.1f}s...")
            await asyncio.sleep(wait_time)
        
        raise Exception(f"Rate limit timeout after {max_wait}s")

# Global rate limiter instance
rate_limiter = TokenBucketRateLimiter(RateLimitConfig())

# Enhanced OpenAI API wrapper with rate limiting
class RateLimitedOpenAIClient:
    """
    OpenAI client wrapper that mimics the structure of AsyncOpenAI
    and has built-in rate limiting.
    """
    def __init__(self, client, rate_limiter: TokenBucketRateLimiter):
        self._client = client
        self.rate_limiter = rate_limiter
        self.chat = self._Chat(self)

    class _Chat:
        def __init__(self, parent):
            self.parent = parent
            # Correctly access _Completions through the parent instance
            self.completions = self.parent._Completions(parent) # <--- CORRECTED LINE

    class _Completions:
        def __init__(self, parent):
            self.parent = parent

        def _estimate_tokens(self, messages: list, max_tokens: int = 500) -> int:
            """Rough token estimation for rate limiting"""
            total_chars = sum(len(str(msg)) for msg in messages)
            return int(total_chars / 4) + max_tokens

        async def create(self, **kwargs):
            """Rate-limited chat completions create method."""
            messages = kwargs.get('messages', [])
            max_tokens = kwargs.get('max_completion_tokens', kwargs.get('max_tokens', 500))
            estimated_tokens = self._estimate_tokens(messages, max_tokens)
            
            await self.parent.rate_limiter.wait_for_capacity(estimated_tokens)
            
            return await self.parent._client.chat.completions.create(**kwargs)

# This rate limiter will be imported and used in langchain_utils.py
# The rate_limited_client will be created there after openai_client is initialized