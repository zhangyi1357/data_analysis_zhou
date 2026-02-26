from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class AppConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    classify_model: str = "deepseek-chat"
    insight_model: str = "deepseek-reasoner"
    max_concurrency: int = 6
    timeout_sec: int = 60
    prompt_version: str = "v1"

    @classmethod
    def from_env(
        cls,
        classify_model: str = "deepseek-chat",
        insight_model: str = "deepseek-reasoner",
        max_concurrency: int = 6,
        timeout_sec: int = 60,
    ) -> "AppConfig":
        return cls(
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            classify_model=classify_model,
            insight_model=insight_model,
            max_concurrency=max_concurrency,
            timeout_sec=timeout_sec,
        )
