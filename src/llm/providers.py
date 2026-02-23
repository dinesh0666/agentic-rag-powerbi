"""LLM Integration layer — Gemini, OpenRouter, Ollama (unchanged from agentic-rag)."""

import os
from abc import ABC, abstractmethod
from typing import Optional

from langchain_community.chat_models import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama


class LLMProvider(ABC):
    @abstractmethod
    def get_llm(self, **kwargs): ...

    @abstractmethod
    def get_embeddings(self): ...


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not set")

    def get_llm(self, model: str = "gemini-2.0-flash", temperature: float = 0.1, **kwargs):
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=self.api_key,
            temperature=temperature,
            **kwargs,
        )

    def get_embeddings(self):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=self.api_key,
        )


class OpenRouterProvider(LLMProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not set")

    def get_llm(self, model: str = "openai/gpt-4o-mini", temperature: float = 0.1, **kwargs):
        return ChatOpenAI(
            model=model,
            openai_api_key=self.api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=temperature,
            **kwargs,
        )

    def get_embeddings(self):
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class OllamaProvider(LLMProvider):
    DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    def get_llm(self, model: Optional[str] = None, temperature: float = 0.1, **kwargs):
        return ChatOllama(
            model=model or self.DEFAULT_MODEL,
            base_url=self.base_url,
            temperature=temperature,
            # Prevent hanging on slow/large models
            request_timeout=float(os.getenv("OLLAMA_TIMEOUT", "180")),
            num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "4096")),
            **kwargs,
        )

    def get_embeddings(self):
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class LLMFactory:
    _providers = {
        "gemini": GeminiProvider,
        "openrouter": OpenRouterProvider,
        "ollama": OllamaProvider,
    }

    @classmethod
    def create_provider(
        cls,
        provider_name: str,
        api_key: Optional[str] = None,
        ollama_url: Optional[str] = None,
    ) -> LLMProvider:
        provider_name = provider_name.lower()
        if provider_name not in cls._providers:
            raise ValueError(f"Unknown provider '{provider_name}'. Available: {list(cls._providers)}")
        if provider_name == "ollama":
            base_url = ollama_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            return cls._providers[provider_name](base_url=base_url)
        # Gemini / OpenRouter — runtime api_key overrides env var
        return cls._providers[provider_name](api_key=api_key or None)

    @classmethod
    def get_llm(
        cls,
        provider_name: Optional[str] = None,
        api_key: Optional[str] = None,
        ollama_url: Optional[str] = None,
        **kwargs,
    ):
        name = provider_name or os.getenv("LLM_PROVIDER", "gemini")
        model = kwargs.pop("model", None) or os.getenv("LLM_MODEL")
        provider = cls.create_provider(name, api_key=api_key, ollama_url=ollama_url)
        return provider.get_llm(**({"model": model} if model else {}), **kwargs)

    @classmethod
    def get_embeddings(cls, provider_name: Optional[str] = None):
        name = provider_name or os.getenv("LLM_PROVIDER", "gemini")
        return cls.create_provider(name).get_embeddings()
