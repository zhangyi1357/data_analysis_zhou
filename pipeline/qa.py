from __future__ import annotations

from typing import Dict, Any

import pandas as pd

from .schemas import DIMENSIONS


def make_qa_sample(df: pd.DataFrame, per_dimension: int = 40) -> pd.DataFrame:
    blocks = []
    half = max(1, per_dimension // 2)

    for dim in DIMENSIONS:
        pos = (
            df[df[f"is_{dim}"] == True]
            .sort_values(f"conf_{dim}", ascending=False)
            .head(half)
            .copy()
        )
        border = (
            df[(df[f"conf_{dim}"] >= 0.4) & (df[f"conf_{dim}"] <= 0.6)]
            .sort_values(f"conf_{dim}", ascending=True)
            .head(per_dimension - len(pos))
            .copy()
        )
        block = pd.concat([pos, border], ignore_index=True)
        if len(block) < per_dimension:
            remain = per_dimension - len(block)
            existing = set(block["review_uid"].tolist())
            fallback = df[~df["review_uid"].isin(existing)].head(remain).copy()
            block = pd.concat([block, fallback], ignore_index=True)
        block["qa_target_dimension"] = dim
        blocks.append(block)

    out = pd.concat(blocks, ignore_index=True) if blocks else df.head(0).copy()
    out = out.drop_duplicates(subset=["review_uid", "qa_target_dimension"]).reset_index(drop=True)

    for dim in DIMENSIONS:
        out[f"human_is_{dim}"] = ""
    return out


def _to_bool(v: Any) -> bool:
    s = str(v).strip().lower()
    return s in {"1", "true", "yes", "y", "t"}


def qa_score(df: pd.DataFrame) -> Dict[str, Any]:
    results = {}
    total_match = 0
    total_cmp = 0

    for dim in DIMENSIONS:
        pred_col = f"is_{dim}"
        human_col = f"human_is_{dim}"
        if human_col not in df.columns:
            continue

        valid = df[df[human_col].astype(str).str.strip().ne("")].copy()
        if valid.empty:
            continue

        y_true = valid[human_col].map(_to_bool)
        y_pred = valid[pred_col].astype(bool)

        tp = int(((y_true == True) & (y_pred == True)).sum())
        fp = int(((y_true == False) & (y_pred == True)).sum())
        fn = int(((y_true == True) & (y_pred == False)).sum())
        tn = int(((y_true == False) & (y_pred == False)).sum())

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        match = int((y_true == y_pred).sum())
        total_match += match
        total_cmp += len(valid)

        results[dim] = {
            "n": int(len(valid)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": match / len(valid) if len(valid) else 0.0,
        }

    results["overall"] = {
        "n": total_cmp,
        "accuracy": (total_match / total_cmp) if total_cmp else 0.0,
    }
    return results
