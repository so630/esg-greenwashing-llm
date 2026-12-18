"""Ollama implementation behind the RAG pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import ollama

from rag.utils import load_yaml

LOGGER = logging.getLogger(__name__)


class OllamaGenerator:
    """Uses a local Ollama model for generation."""

    def __init__(self, model: str, system_prompt: str | None = None):
        self.model = model
        self.system_prompt = system_prompt

    @classmethod
    def from_config(cls, config_path: str | Path):

        config = load_yaml(config_path)

        llm_config = config["llm"]

        LOGGER.info("Using Ollama model: %s", llm_config["model"])

        return cls(
            model=llm_config["model"],
            system_prompt=llm_config.get("system_prompt"),
        )

    def generate(self, prompt: str):

        LOGGER.info("Generating answer")

        messages = []

        if self.system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": self.system_prompt,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        response = ollama.chat(
            model=self.model,
            messages=messages,
            options={
                "num_ctx": 12288
            }
        )

        return response["message"]["content"].strip()