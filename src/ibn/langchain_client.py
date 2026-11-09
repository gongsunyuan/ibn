from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Self

from dotenv import find_dotenv, load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI


class LangChainClient:
    """Adapt a LangChain chat model to the text client used by LLMDecisionMaker."""

    def __init__(self, model: BaseChatModel):
        self.model = model

    @classmethod
    def from_env(cls, *, timeout_s: float = 30.0, env_file: str | Path | None = ".env") -> Self:
        """Build an OpenAI-compatible chat client from environment variables.

        Args:
            timeout_s: Positive request timeout in seconds.
            env_file: Optional dotenv file. By default, discover the nearest ``.env`` in
                the current directory or its parents. Existing process environment
                variables take precedence.

        Returns:
            A client backed by :class:`ChatOpenAI`, with automatic retries disabled.

        Raises:
            ValueError: If ``OPENAI_MODEL`` is missing or the timeout is invalid.
        """
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive finite number")
        if env_file is not None:
            if str(env_file) == ".env":
                discovered_path = find_dotenv(usecwd=True)
                if discovered_path:
                    load_dotenv(discovered_path, override=False)
            else:
                load_dotenv(env_file, override=False)
        model_name = os.environ.get("OPENAI_MODEL")
        if not model_name or not model_name.strip():
            raise ValueError("OPENAI_MODEL environment variable is required")
        model = ChatOpenAI(
            model=model_name.strip(),
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            timeout=timeout_s,
            max_retries=0,
        )
        return cls(model)

    def complete(self, prompt: str) -> str:
        """Return string content from one chat-model invocation.

        Args:
            prompt: Prompt passed unchanged to the model.

        Returns:
            The model's raw text content.

        Raises:
            TypeError: If the model returns structured content instead of text.
        """
        response = self.model.invoke(prompt)
        if not isinstance(response.content, str):
            raise TypeError("LangChain response content must be a string")
        return response.content
