"""
LexiCore Model Manager
------------------------
Automatic detection and management of available LLM providers.
Supports:
  - Ollama (local models at localhost:11434)
  - OpenAI (GPT-4o, GPT-4o-mini via API key)
  - DeepSeek (DeepSeek-V3, DeepSeek-Chat via API key)

Uses the OpenAI-compatible API interface for ALL providers,
meaning only the `openai` Python package is needed as a universal client.
"""

import os
import logging
import urllib.request
import json
from dataclasses import dataclass, field, asdict
from typing import Optional

logger = logging.getLogger("LexiCore.ModelManager")


@dataclass
class ModelInfo:
    """Describes a single available LLM model."""
    id: str                    # Unique ID for selection, e.g. "ollama/qwen2.5:7b"
    name: str                  # Human-readable name
    provider: str              # "ollama" | "openai" | "deepseek"
    model_id: str              # The actual model ID to send to the API
    base_url: str              # The API base URL
    api_key: str = ""          # API key (empty for Ollama)
    context_window: int = 8192
    is_local: bool = False
    description: str = ""


class ModelManager:
    """
    Discovers and manages available LLM models across all supported providers.
    Thread-safe singleton pattern.
    """

    def __init__(self):
        self.models: dict[str, ModelInfo] = {}
        self.active_model_id: Optional[str] = None
        self._discovered = False

    def discover_all(self) -> list[dict]:
        """
        Probe all supported providers and build the available model catalog.
        Returns a list of model info dicts.
        """
        self.models = {}
        self._discover_ollama()
        self._discover_openai()
        self._discover_deepseek()

        if self.models:
            # Auto-select the first available model if none is set
            if not self.active_model_id or self.active_model_id not in self.models:
                # Priority: OpenAI > DeepSeek > Ollama
                for provider in ["openai", "deepseek", "ollama"]:
                    for mid, model in self.models.items():
                        if model.provider == provider:
                            self.active_model_id = mid
                            break
                    if self.active_model_id:
                        break

        self._discovered = True
        logger.info(f"Model discovery complete: {len(self.models)} models found. "
                     f"Active: {self.active_model_id}")
        return self.list_models()

    def _discover_ollama(self):
        """Probe Ollama at localhost:11434 for available local models."""
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        try:
            req = urllib.request.Request(f"{ollama_host}/api/tags", method="GET")
            req.add_header("Accept", "application/json")
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
                models = data.get("models", [])

                for m in models:
                    name = m.get("name", "unknown")
                    model_id = f"ollama/{name}"
                    size_gb = m.get("size", 0) / (1024**3)
                    param_info = f"{size_gb:.1f}GB" if size_gb > 0 else ""

                    self.models[model_id] = ModelInfo(
                        id=model_id,
                        name=f"{name} (Local)",
                        provider="ollama",
                        model_id=name,
                        base_url=f"{ollama_host}/v1",
                        api_key="ollama",              # Ollama doesn't need a key but openai lib requires non-empty
                        is_local=True,
                        description=f"Ollama local model {param_info}",
                        context_window=_estimate_context(name),
                    )

                logger.info(f"Ollama: Found {len(models)} local model(s)")
        except Exception as e:
            logger.info(f"Ollama: Not available ({e})")

    def _discover_openai(self):
        """Check for OpenAI API key and register standard models."""
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            logger.info("OpenAI: No API key found (OPENAI_API_KEY)")
            return

        standard_models = [
            ("openai/gpt-4o", "GPT-4o", "gpt-4o", 128000,
             "OpenAI flagship model - best for complex legal reasoning"),
            ("openai/gpt-4o-mini", "GPT-4o Mini", "gpt-4o-mini", 128000,
             "Fast and cost-effective, good for simpler queries"),
        ]
        for mid, name, model_id, ctx, desc in standard_models:
            self.models[mid] = ModelInfo(
                id=mid,
                name=name,
                provider="openai",
                model_id=model_id,
                base_url="https://api.openai.com/v1",
                api_key=api_key,
                context_window=ctx,
                is_local=False,
                description=desc,
            )
        logger.info(f"OpenAI: Registered {len(standard_models)} model(s)")

    def _discover_deepseek(self):
        """Check for DeepSeek API key and register models."""
        api_key = os.getenv("DEEPSEEK_API_KEY", "")
        if not api_key:
            logger.info("DeepSeek: No API key found (DEEPSEEK_API_KEY)")
            return

        standard_models = [
            ("deepseek/deepseek-chat", "DeepSeek-V3", "deepseek-chat", 65536,
             "DeepSeek V3 - excellent Chinese legal reasoning"),
            ("deepseek/deepseek-reasoner", "DeepSeek-R1", "deepseek-reasoner", 65536,
             "DeepSeek R1 - deep chain-of-thought reasoning"),
        ]
        for mid, name, model_id, ctx, desc in standard_models:
            self.models[mid] = ModelInfo(
                id=mid,
                name=name,
                provider="deepseek",
                model_id=model_id,
                base_url="https://api.deepseek.com",
                api_key=api_key,
                context_window=ctx,
                is_local=False,
                description=desc,
            )
        logger.info(f"DeepSeek: Registered {len(standard_models)} model(s)")

    def list_models(self) -> list[dict]:
        """Return all available models as dicts (safe for JSON serialization)."""
        result = []
        for model in self.models.values():
            d = asdict(model)
            # Mask API keys in response
            if d.get("api_key"):
                d["api_key"] = "***"
            d["is_active"] = (model.id == self.active_model_id)
            result.append(d)
        return result

    def select_model(self, model_id: str) -> Optional[ModelInfo]:
        """
        Select a model by its ID. Returns the ModelInfo if found.
        Raises ValueError if not found.
        """
        if model_id not in self.models:
            raise ValueError(f"Model '{model_id}' not found. Available: {list(self.models.keys())}")
        self.active_model_id = model_id
        logger.info(f"Active model changed to: {model_id}")
        return self.models[model_id]

    def get_active_model(self) -> Optional[ModelInfo]:
        """Get the currently active model, or None if no models available."""
        if self.active_model_id and self.active_model_id in self.models:
            return self.models[self.active_model_id]
        return None

    def has_llm(self) -> bool:
        """Check if any LLM model is available."""
        return len(self.models) > 0


def _estimate_context(model_name: str) -> int:
    """Estimate context window size from model name hints."""
    name_lower = model_name.lower()
    if "128k" in name_lower: return 131072
    if "64k" in name_lower: return 65536
    if "32k" in name_lower: return 32768
    if "qwen" in name_lower: return 32768
    if "llama" in name_lower: return 8192
    if "deepseek" in name_lower: return 65536
    if "gemma" in name_lower: return 8192
    if "phi" in name_lower: return 16384
    return 8192


# Singleton instance
model_manager = ModelManager()
