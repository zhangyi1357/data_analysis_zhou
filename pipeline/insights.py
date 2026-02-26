from __future__ import annotations

import json
from typing import Dict, Any, List, Tuple

import pandas as pd
import requests

from .config import AppConfig
from .schemas import DIMENSIONS, NEGATIVE_SENTIMENTS
from .utils import extract_json_object


def aggregate_metrics(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    groups: List[Tuple[str, pd.DataFrame]]
    if group_col is None:
        groups = [("overall", df)]
    else:
        groups = [(str(k), g) for k, g in df.groupby(group_col)]

    rows = []
    for key, g in groups:
        n = len(g)
        for dim in DIMENSIONS:
            related = g[f"is_{dim}"] == True
            mentioned_n = int(related.sum())
            negative_n = int((related & g[f"sentiment_{dim}"].isin(NEGATIVE_SENTIMENTS)).sum())
            avg_conf = float(g.loc[related, f"conf_{dim}"].mean()) if mentioned_n else 0.0
            avg_rating = float(g.loc[related, "rating"].mean()) if mentioned_n else 0.0
            rows.append(
                {
                    "slice_key": key,
                    "dimension": dim,
                    "sample_size": n,
                    "mentioned_n": mentioned_n,
                    "mention_rate": (mentioned_n / n) if n else 0.0,
                    "negative_n": negative_n,
                    "negative_rate": (negative_n / mentioned_n) if mentioned_n else 0.0,
                    "avg_confidence": avg_conf,
                    "avg_rating_when_mentioned": avg_rating,
                }
            )
    return pd.DataFrame(rows)


def extract_evidence_quotes(df: pd.DataFrame, slice_col: str | None) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    scopes: List[Tuple[str, pd.DataFrame]]
    if slice_col is None:
        scopes = [("overall", df)]
    else:
        scopes = [(str(k), g) for k, g in df.groupby(slice_col)]

    result: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for skey, g in scopes:
        result[skey] = {}
        for dim in DIMENSIONS:
            candidate = g[g[f"is_{dim}"] == True].copy()
            candidate = candidate.sort_values([f"conf_{dim}", "review_text"], ascending=[False, False]).head(12)
            quotes = []
            for _, r in candidate.iterrows():
                quotes.append(
                    {
                        "review_id": str(r.get("review_id", "")),
                        "review_uid": str(r.get("review_uid", "")),
                        "confidence": float(r.get(f"conf_{dim}", 0.0)),
                        "sentiment": str(r.get(f"sentiment_{dim}", "neutral")),
                        "quote": str(r.get("review_text", "")),
                    }
                )
            result[skey][dim] = quotes
    return result


class DeepSeekInsightWriter:
    def __init__(self, cfg: AppConfig, prompt_text: str):
        self.cfg = cfg
        self.prompt_text = prompt_text
        self.endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"

    def write(self, payload_obj: Dict[str, Any]) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.cfg.insight_model,
            "messages": [
                {"role": "system", "content": self.prompt_text},
                {"role": "user", "content": json.dumps(payload_obj, ensure_ascii=False)},
            ],
            "temperature": 0.3,
        }
        resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=self.cfg.timeout_sec)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(extract_json_object(content))
        except Exception:
            return {"raw_text": content}


def generate_insights(
    df: pd.DataFrame,
    cfg: AppConfig,
    prompt_text: str,
    use_api: bool = True,
) -> Dict[str, Any]:
    agg_overall = aggregate_metrics(df, None)
    agg_game = aggregate_metrics(df, "game")
    agg_platform = aggregate_metrics(df, "platform")

    ev_overall = extract_evidence_quotes(df, None)
    ev_game = extract_evidence_quotes(df, "game")
    ev_platform = extract_evidence_quotes(df, "platform")

    if not use_api:
        return {
            "overall": {"note": "insight api skipped", "stats": agg_overall.to_dict(orient="records")},
            "by_game": {"note": "insight api skipped", "stats": agg_game.to_dict(orient="records")},
            "by_platform": {"note": "insight api skipped", "stats": agg_platform.to_dict(orient="records")},
            "agg_overall": agg_overall,
            "agg_game": agg_game,
            "agg_platform": agg_platform,
        }

    writer = DeepSeekInsightWriter(cfg, prompt_text)

    overall_payload = {
        "scope": "overall",
        "stats": agg_overall.to_dict(orient="records"),
        "evidence": ev_overall,
        "language": "zh",
    }

    game_payload = {
        "scope": "game",
        "stats": agg_game.to_dict(orient="records"),
        "evidence": ev_game,
        "language": "zh",
    }

    platform_payload = {
        "scope": "platform",
        "stats": agg_platform.to_dict(orient="records"),
        "evidence": ev_platform,
        "language": "zh",
    }

    return {
        "overall": writer.write(overall_payload),
        "by_game": writer.write(game_payload),
        "by_platform": writer.write(platform_payload),
        "agg_overall": agg_overall,
        "agg_game": agg_game,
        "agg_platform": agg_platform,
    }
