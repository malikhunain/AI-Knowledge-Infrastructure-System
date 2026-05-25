# /src/llm/clients.py
"""
LLM client implementations for multiple providers
Implements FR-16, FR-17: Model agnosticism and switching
"""
from typing import Optional, Dict, Any
import logging
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
import httpx

from config.settings import settings
from src.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class OpenAIClient(BaseLLM):
    """
    OpenAI API client
    Implements FR-16: OpenAI model support
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        logger.info(f"OpenAI client initialized with model: {self.model_name}")
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Generate text completion using OpenAI
        Implements FR-13: Context-constrained generation
        """
        try:
            messages = []
            
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            messages.append({"role": "user", "content": prompt})
            
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **kwargs
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise
    
    async def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken"""
        try:
            import tiktoken
            
            # Get encoding for model
            if "gpt-4" in self.model_name:
                encoding = tiktoken.encoding_for_model("gpt-4")
            elif "gpt-3.5" in self.model_name:
                encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
            else:
                encoding = tiktoken.get_encoding("cl100k_base")
            
            return len(encoding.encode(text))
            
        except Exception as e:
            logger.error(f"Token counting error: {e}")
            # Fallback approximation
            return len(text.split()) * 1.3
    
    async def validate_connection(self) -> bool:
        """Test OpenAI API connection"""
        try:
            await self.client.models.list()
            return True
        except Exception as e:
            logger.error(f"OpenAI connection validation failed: {e}")
            return False


class AnthropicClient(BaseLLM):
    """
    Anthropic Claude API client
    Implements FR-16: Anthropic model support
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
        logger.info(f"Anthropic client initialized with model: {self.model_name}")
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Generate text completion using Anthropic Claude
        Implements FR-13: Context-constrained generation
        """
        try:
            response = await self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt if system_prompt else "",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                **kwargs
            )
            
            return response.content[0].text
            
        except Exception as e:
            logger.error(f"Anthropic generation error: {e}")
            raise
    
    async def count_tokens(self, text: str) -> int:
        """
        Count tokens for Anthropic
        Anthropic uses similar tokenization to GPT
        """
        try:
            # Anthropic doesn't provide token counting API
            # Use approximation: ~1 token per 4 characters
            return len(text) // 4
            
        except Exception as e:
            logger.error(f"Token counting error: {e}")
            return len(text.split()) * 1.3
    
    async def validate_connection(self) -> bool:
        """Test Anthropic API connection"""
        try:
            # Make a minimal request to test connection
            await self.client.messages.create(
                model=self.model_name,
                max_tokens=10,
                messages=[{"role": "user", "content": "Hi"}]
            )
            return True
        except Exception as e:
            logger.error(f"Anthropic connection validation failed: {e}")
            return False


class LocalLLMClient(BaseLLM):
    """
    Local LLM client (Ollama, vLLM, etc.)
    Implements FR-16: Self-hosted model support
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.base_url = settings.LOCAL_LLM_URL
        self.client = httpx.AsyncClient(timeout=60.0)
        logger.info(f"Local LLM client initialized: {self.base_url}/{self.model_name}")
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Generate text using local LLM (Ollama-compatible API)
        Implements FR-13: Context-constrained generation
        """
        try:
            # Build full prompt with system instruction
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            # Call Ollama-compatible API
            response = await self.client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": full_prompt,
                    "temperature": self.temperature,
                    "options": {
                        "num_predict": self.max_tokens
                    },
                    "stream": False
                }
            )
            
            response.raise_for_status()
            result = response.json()
            
            return result.get("response", "")
            
        except Exception as e:
            logger.error(f"Local LLM generation error: {e}")
            raise
    
    async def count_tokens(self, text: str) -> int:
        """Approximate token count for local models"""
        # Most local models use similar tokenization
        return len(text.split()) * 1.3
    
    async def validate_connection(self) -> bool:
        """Test local LLM connection"""
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Local LLM connection validation failed: {e}")
            return False
    
    async def __del__(self):
        """Cleanup"""
        await self.client.aclose()


class LLMFactory:
    """
    Factory for creating LLM clients
    Implements FR-17: Model switching without code changes
    """
    
    @staticmethod
    def create_llm(
        provider: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> BaseLLM:
        """
        Create LLM client based on provider
        
        Args:
            provider: LLM provider ("openai", "anthropic", "local")
            model: Model name
            **kwargs: Additional parameters
            
        Returns:
            LLM client instance
        """
        provider = provider or settings.LLM_PROVIDER
        model = model or settings.LLM_MODEL
        
        # Merge with settings
        config = {
            "model_name": model,
            "temperature": kwargs.get("temperature", settings.LLM_TEMPERATURE),
            "max_tokens": kwargs.get("max_tokens", settings.LLM_MAX_TOKENS),
            **kwargs
        }
        
        if provider == "openai":
            return OpenAIClient(**config)
        elif provider == "anthropic":
            return AnthropicClient(**config)
        elif provider == "local":
            return LocalLLMClient(**config)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
    
    @staticmethod
    async def validate_all_providers() -> Dict[str, bool]:
        """
        Test all configured providers
        
        Returns:
            Dictionary of provider: is_valid
        """
        results = {}
        
        providers_to_test = []
        
        if settings.OPENAI_API_KEY:
            providers_to_test.append(("openai", settings.LLM_MODEL))
        
        if settings.ANTHROPIC_API_KEY:
            providers_to_test.append(("anthropic", "claude-3-sonnet-20240229"))
        
        if settings.LOCAL_LLM_URL:
            providers_to_test.append(("local", settings.LLM_MODEL))
        
        for provider, model in providers_to_test:
            try:
                client = LLMFactory.create_llm(provider=provider, model=model)
                is_valid = await client.validate_connection()
                results[provider] = is_valid
            except Exception as e:
                logger.error(f"Error testing {provider}: {e}")
                results[provider] = False
        
        return results