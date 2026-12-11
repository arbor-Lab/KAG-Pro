#!/usr/bin/env python3
"""External API clients for benchmarking against commercial AI models.

Supports:
- OpenAI GPT-4/GPT-3.5
- Other common LLM APIs
"""

import os
import time
from abc import ABC, abstractmethod
from typing import Optional


class ExternalAIClient(ABC):
    """Base class for external AI API clients."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
    
    @abstractmethod
    def query(self, question: str) -> dict:
        """Send a query and get the response."""
        pass
    
    def get_response_time(self, start_time: float) -> float:
        return round(time.time() - start_time, 3)


class OpenAIClient(ExternalAIClient):
    """OpenAI API client for GPT models."""
    
    def __init__(self, model_name: str = "gpt-4", api_key: Optional[str] = None):
        super().__init__(model_name)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("Please install openai package: pip install openai")
    
    def query(self, question: str) -> dict:
        """Query OpenAI API."""
        try:
            start_time = time.time()
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "你是一位耐心的中小学教师，请用清晰易懂的方式回答学生的问题。"},
                    {"role": "user", "content": question},
                ],
                temperature=0.3,
                max_tokens=1024,
            )
            elapsed = self.get_response_time(start_time)
            answer = response.choices[0].message.content or ""
            return {
                "answer": answer,
                "response_time": elapsed,
                "model": self.model_name,
                "success": True,
            }
        except Exception as e:
            return {
                "answer": "",
                "response_time": 0.0,
                "model": self.model_name,
                "success": False,
                "error": str(e),
            }


class OpenAICompatibleClient(ExternalAIClient):
    """Generic client for OpenAI-compatible APIs (DeepSeek, Moonshot, Zhipu, etc.)."""

    def __init__(self, model_name: str, base_url: str, api_key: str):
        super().__init__(model_name)
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        except ImportError:
            raise ImportError("Please install openai package: pip install openai")

    def query(self, question: str) -> dict:
        try:
            start_time = time.time()
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "你是一位耐心的中小学教师，请用清晰易懂的方式回答学生的问题。"},
                    {"role": "user", "content": question},
                ],
                temperature=0.3,
                max_tokens=1024,
            )
            elapsed = self.get_response_time(start_time)
            answer = response.choices[0].message.content or ""
            return {
                "answer": answer,
                "response_time": elapsed,
                "model": self.model_name,
                "success": True,
            }
        except Exception as e:
            return {
                "answer": "",
                "response_time": 0.0,
                "model": self.model_name,
                "success": False,
                "error": str(e),
            }


# Registry of known providers
PROVIDER_PRESETS = {
    "openai": {"default_model": "gpt-4o"},
    "deepseek": {
        "default_model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "moonshot": {
        "default_model": "moonshot-v1-8k",
        "base_url": "https://api.moonshot.cn/v1",
        "env_key": "MOONSHOT_API_KEY",
    },
}


def create_client(provider: str, model_name: str | None = None) -> ExternalAIClient:
    """Factory: create an external API client by provider name."""
    provider = provider.lower()
    if provider not in PROVIDER_PRESETS:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(PROVIDER_PRESETS)}")

    preset = PROVIDER_PRESETS[provider]
    model = model_name or preset["default_model"]

    if provider == "openai":
        return OpenAIClient(model_name=model)
    # OpenAI-compatible providers
    api_key = os.getenv(preset["env_key"], "")
    if not api_key:
        raise ValueError(f"API key not found. Set {preset['env_key']} environment variable.")
    return OpenAICompatibleClient(model_name=model, base_url=preset["base_url"], api_key=api_key)
