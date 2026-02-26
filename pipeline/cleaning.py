from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd

EN_STOPWORDS = {
    "the",
    "is",
    "are",
    "and",
    "to",
    "of",
    "for",
    "in",
    "it",
    "this",
    "that",
    "game",
    "very",
    "good",
    "bad",
    "with",
    "on",
    "my",
    "you",
}


@dataclass
class CleanConfig:
    start_date: str = "2021-01-01"
    end_date: str = "2025-12-31"
    min_chars: int = 20
    min_tokens: int = 4


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", str(text).lower())


def is_english_like(text: str) -> bool:
    if not text:
        return False
    s = str(text)
    all_letters = sum(ch.isalpha() for ch in s)
    ascii_letters = sum(ch.isascii() and ch.isalpha() for ch in s)
    if all_letters == 0:
        return False
    letter_ratio = ascii_letters / all_letters
    tokens = _tokenize(s)
    stop_cnt = sum(t in EN_STOPWORDS for t in tokens)

    if letter_ratio < 0.6:
        return False
    if len(tokens) >= 4 and stop_cnt == 0 and letter_ratio < 0.8:
        return False
    return True


def filter_english(df: pd.DataFrame) -> pd.Series:
    lang = df["review_language"].astype(str).str.strip().str.lower()
    return lang.eq("en") & df["review_text"].map(is_english_like)


def parse_utc_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def within_date_window(ts: pd.Series, start_date: str, end_date: str) -> pd.Series:
    start = pd.Timestamp(start_date, tz="UTC")
    end = pd.Timestamp(end_date + " 23:59:59", tz="UTC")
    return ts.ge(start) & ts.le(end)


def low_info_mask(text: pd.Series, min_chars: int, min_tokens: int) -> pd.Series:
    chars = text.astype(str).str.len()
    tokens = text.astype(str).map(lambda x: len(_tokenize(x)))
    return (chars < min_chars) | (tokens < min_tokens)


def clean_reviews(df: pd.DataFrame, cfg: CleanConfig) -> Tuple[pd.DataFrame, Dict[str, int]]:
    report: Dict[str, int] = {}
    current = df.copy()
    report["raw_total"] = len(current)

    current = current[current["review_text"].astype(str).str.strip().ne("")]
    report["after_non_empty"] = len(current)

    current = current.drop_duplicates(subset=["review_uid"], keep="first")
    report["after_dedup"] = len(current)

    eng_mask = filter_english(current)
    report["dropped_non_english"] = int((~eng_mask).sum())
    current = current[eng_mask].copy()
    report["after_english"] = len(current)

    current["submission_dt_utc"] = parse_utc_datetime(current["submission_date"])
    date_mask = within_date_window(current["submission_dt_utc"], cfg.start_date, cfg.end_date)
    report["dropped_out_of_time_window"] = int((~date_mask).sum())
    current = current[date_mask].copy()
    report["after_time_window"] = len(current)

    short_mask = low_info_mask(current["review_text"], cfg.min_chars, cfg.min_tokens)
    report["dropped_low_info"] = int(short_mask.sum())
    current = current[~short_mask].copy()
    report["final_cleaned"] = len(current)

    current = current.sort_values("submission_dt_utc").reset_index(drop=True)
    return current, report
