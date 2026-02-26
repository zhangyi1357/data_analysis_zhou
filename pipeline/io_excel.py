from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from .utils import normalize_space, sha256_text


def discover_excel_files(input_dir: str | Path) -> List[Path]:
    root = Path(input_dir)
    files = sorted(root.glob("*.xlsx"))
    return [f for f in files if not f.name.startswith("~$")]


def infer_game_platform(filename: str) -> Tuple[str, str]:
    lower = filename.lower()
    game = filename.split("+")[0].strip()
    if "google" in lower:
        platform = "google_play"
    elif "apple" in lower or "app store" in lower:
        platform = "apple_store"
    else:
        platform = "unknown"
    return game, platform


def _pick_col(df: pd.DataFrame, *candidates: str) -> str | None:
    cols = {str(c).strip().lower(): c for c in df.columns}
    for c in candidates:
        hit = cols.get(c.strip().lower())
        if hit is not None:
            return hit
    return None


def read_excel_normalized(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_excel(p)
    game, platform = infer_game_platform(p.name)

    col_review_id = _pick_col(df, "Review ID")
    col_date = _pick_col(df, "Submission date")
    col_lang = _pick_col(df, "Review Language")
    col_rating = _pick_col(df, "Rating")
    col_review = _pick_col(df, "Review")
    col_title = _pick_col(df, "Title")
    col_appid = _pick_col(df, "AppID")
    col_appname = _pick_col(df, "AppName")
    col_permalink = _pick_col(df, "Permalink")

    out = pd.DataFrame(index=df.index)
    out["source_file"] = p.name
    out["game"] = game
    out["platform"] = platform
    out["review_id"] = df[col_review_id] if col_review_id else ""
    out["submission_date"] = df[col_date] if col_date else ""
    out["review_language"] = df[col_lang] if col_lang else ""
    out["rating"] = df[col_rating] if col_rating else None
    out["title"] = df[col_title] if col_title else ""
    out["review_text"] = df[col_review] if col_review else ""
    out["app_id"] = df[col_appid] if col_appid else ""
    out["app_name"] = df[col_appname] if col_appname else ""
    out["permalink"] = df[col_permalink] if col_permalink else ""

    out["title"] = out["title"].fillna("").map(normalize_space)
    out["review_text"] = out["review_text"].fillna("").map(normalize_space)
    out["review_text"] = out.apply(
        lambda r: r["review_text"] if r["review_text"] else r["title"], axis=1
    )

    out["review_uid"] = out.apply(
        lambda r: _build_uid(r["platform"], r["review_id"], r["review_text"], r["submission_date"], r["rating"]),
        axis=1,
    )
    return out


def _build_uid(platform: str, review_id: object, text: str, date: object, rating: object) -> str:
    rid = str(review_id).strip()
    if rid and rid.lower() != "nan":
        return f"{platform}:{rid}"
    payload = f"{platform}|{text}|{date}|{rating}"
    return f"{platform}:h:{sha256_text(payload)[:16]}"


def load_all_excels(input_dir: str | Path) -> pd.DataFrame:
    frames = [read_excel_normalized(p) for p in discover_excel_files(input_dir)]
    if not frames:
        return pd.DataFrame(
            columns=[
                "source_file",
                "game",
                "platform",
                "review_id",
                "submission_date",
                "review_language",
                "rating",
                "title",
                "review_text",
                "app_id",
                "app_name",
                "permalink",
                "review_uid",
            ]
        )
    return pd.concat(frames, ignore_index=True)
