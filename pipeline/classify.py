from __future__ import annotations

import concurrent.futures as cf
import json
import threading
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import pandas as pd
import requests
from tqdm import tqdm

from .config import AppConfig
from .schemas import ClassificationResult, DimensionResult, DEFAULT_DIMENSION_RESULT
from .utils import dump_json, extract_json_object, load_json, sha256_text


class DeepSeekClassifier:
    def __init__(self, cfg: AppConfig, prompt_text: str):
        self.cfg = cfg
        self.prompt_text = prompt_text
        self.endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"

    def classify_text(self, text: str) -> Tuple[ClassificationResult, str, bool, str]:
        payload = {
            "model": self.cfg.classify_model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.prompt_text},
                {"role": "user", "content": text},
            ],
            "temperature": 0.0,
        }
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }

        last_err = ""
        for attempt in range(3):
            try:
                resp = requests.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.cfg.timeout_sec,
                )
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = self._parse_content(content)
                return parsed, content, True, ""
            except Exception as exc:
                last_err = str(exc)
                time.sleep(2 ** attempt)
        empty = ClassificationResult(
            input_ux=DEFAULT_DIMENSION_RESULT,
            onboarding=DEFAULT_DIMENSION_RESULT,
            reward=DEFAULT_DIMENSION_RESULT,
        )
        return empty, "", False, last_err

    def _parse_content(self, content: str) -> ClassificationResult:
        text = extract_json_object(content)
        obj = json.loads(text)

        def parse_dim(name: str) -> DimensionResult:
            d = obj.get(name, {})
            related = bool(d.get("related", False))
            try:
                conf = float(d.get("confidence", 0.0))
            except Exception:
                conf = 0.0
            conf = max(0.0, min(1.0, conf))
            sentiment = str(d.get("sentiment", "neutral")).lower().strip()
            if sentiment not in {"positive", "negative", "neutral", "mixed"}:
                sentiment = "neutral"
            evidence = str(d.get("evidence", "")).strip()[:220]
            return DimensionResult(related=related, confidence=conf, sentiment=sentiment, evidence=evidence)

        return ClassificationResult(
            input_ux=parse_dim("input_ux"),
            onboarding=parse_dim("onboarding"),
            reward=parse_dim("reward"),
        )


def _load_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    data = load_json(cache_path, default={})
    return data if isinstance(data, dict) else {}


def _save_cache(cache_path: Path, cache: Dict[str, Dict[str, Any]]) -> None:
    dump_json(cache_path, cache)


def classify_reviews(
    df: pd.DataFrame,
    cfg: AppConfig,
    prompt_text: str,
    cache_path: str | Path,
    max_concurrency: int = 6,
    use_api: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(cache_file) if use_api else {}

    stats: Dict[str, Any] = {
        "api_calls": 0,
        "cache_hits": 0,
        "parse_failed": 0,
        "rows": len(df),
    }

    classifier = DeepSeekClassifier(cfg, prompt_text) if use_api else None
    lock = threading.Lock()
    out_rows: Dict[int, Dict[str, Any]] = {}

    def process_row(i: int, row: pd.Series) -> None:
        text = str(row["review_text"])
        key = sha256_text(f"{cfg.classify_model}|{cfg.prompt_version}|{text}")
        if use_api and key in cache:
            result = cache[key]
            with lock:
                stats["cache_hits"] += 1
        else:
            if use_api and classifier is not None:
                pred, raw, ok, err = classifier.classify_text(text)
                result = {
                    "pred": pred.to_flat_dict(),
                    "raw_model_response": raw,
                    "parse_ok": ok,
                    "parse_error": err,
                }
            else:
                pred = ClassificationResult(
                    input_ux=DEFAULT_DIMENSION_RESULT,
                    onboarding=DEFAULT_DIMENSION_RESULT,
                    reward=DEFAULT_DIMENSION_RESULT,
                )
                result = {
                    "pred": pred.to_flat_dict(),
                    "raw_model_response": "",
                    "parse_ok": True,
                    "parse_error": "",
                }
            if use_api:
                cache[key] = result
            if use_api:
                with lock:
                    stats["api_calls"] += 1

        if not result.get("parse_ok", False):
            with lock:
                stats["parse_failed"] += 1

        flat = {
            **row.to_dict(),
            **result.get("pred", {}),
            "raw_model_response": result.get("raw_model_response", ""),
            "parse_ok": bool(result.get("parse_ok", False)),
            "parse_error": result.get("parse_error", ""),
        }
        out_rows[i] = flat

    with cf.ThreadPoolExecutor(max_workers=max(1, max_concurrency)) as pool:
        futures = [pool.submit(process_row, i, row) for i, row in df.iterrows()]
        for _ in tqdm(cf.as_completed(futures), total=len(futures), desc="Classifying"):
            pass

    if use_api:
        _save_cache(cache_file, cache)
    classified = pd.DataFrame([out_rows[i] for i in sorted(out_rows)])
    return classified, stats
