from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

import pandas as pd

from .classify import classify_reviews
from .cleaning import CleanConfig, clean_reviews
from .config import AppConfig
from .insights import generate_insights
from .io_excel import load_all_excels
from .qa import make_qa_sample, qa_score
from .utils import dump_json, ensure_dir


def read_prompt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _to_standard_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]):
            out[col] = (
                out[col]
                .fillna("")
                .astype(str)
                .str.replace("\r\n", "\\n", regex=False)
                .str.replace("\n", "\\n", regex=False)
                .str.replace("\r", "\\n", regex=False)
            )
    return out


def run_pipeline(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(args.cache_dir)

    t0 = perf_counter()
    raw_df = load_all_excels(args.input_dir)
    if raw_df.empty:
        raise SystemExit("No .xlsx files found in input directory.")

    clean_cfg = CleanConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        min_chars=args.min_chars,
        min_tokens=args.min_tokens,
    )
    cleaned_df, clean_report = clean_reviews(raw_df, clean_cfg)

    _to_standard_csv(cleaned_df).to_csv(
        output_dir / "cleaned_reviews.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    cleaned_df.to_json(output_dir / "cleaned_reviews.json", orient="records", force_ascii=False, indent=2)

    app_cfg = AppConfig.from_env(
        classify_model=args.classify_model,
        insight_model=args.insight_model,
        max_concurrency=args.max_concurrency,
        timeout_sec=args.timeout_sec,
    )

    if not args.skip_api and not app_cfg.api_key:
        raise SystemExit("DEEPSEEK_API_KEY is required unless --skip-api is set.")

    cls_prompt = read_prompt(args.classification_prompt)
    classified_df, cls_report = classify_reviews(
        cleaned_df,
        cfg=app_cfg,
        prompt_text=cls_prompt,
        cache_path=cache_dir / "classify_cache.json",
        max_concurrency=args.max_concurrency,
        use_api=(not args.skip_api),
    )
    _to_standard_csv(classified_df).to_csv(
        output_dir / "classified_reviews.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    classified_df.to_json(output_dir / "classified_reviews.json", orient="records", force_ascii=False, indent=2)

    ins_prompt = read_prompt(args.insight_prompt)
    insight_obj = generate_insights(
        classified_df,
        cfg=app_cfg,
        prompt_text=ins_prompt,
        use_api=(not args.skip_api),
    )

    agg_overall = insight_obj.pop("agg_overall")
    agg_game = insight_obj.pop("agg_game")
    agg_platform = insight_obj.pop("agg_platform")

    _to_standard_csv(agg_overall).to_csv(
        output_dir / "agg_overall.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    _to_standard_csv(agg_game).to_csv(
        output_dir / "agg_by_game.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    _to_standard_csv(agg_platform).to_csv(
        output_dir / "agg_by_platform.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )

    dump_json(output_dir / "insights_overall.json", insight_obj.get("overall", {}))
    dump_json(output_dir / "insights_by_game.json", insight_obj.get("by_game", {}))
    dump_json(output_dir / "insights_by_platform.json", insight_obj.get("by_platform", {}))

    qa_df = make_qa_sample(classified_df, per_dimension=args.qa_per_dimension)
    _to_standard_csv(qa_df).to_csv(
        output_dir / "qa_sample.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_ALL,
    )
    qa_df.to_json(output_dir / "qa_sample.json", orient="records", force_ascii=False, indent=2)

    elapsed = perf_counter() - t0
    run_report = {
        "input_dir": str(args.input_dir),
        "output_dir": str(output_dir),
        "time_window": {"start": args.start_date, "end": args.end_date},
        "clean_report": clean_report,
        "classification_report": cls_report,
        "total_elapsed_sec": elapsed,
    }
    dump_json(output_dir / "run_report.json", run_report)


def run_qa_score(args: argparse.Namespace) -> None:
    path = Path(args.qa_labeled_file)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_json(path)
    result = qa_score(df)
    dump_json(args.output, result)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Game review analysis pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run full pipeline")
    run.add_argument("--input-dir", default=".")
    run.add_argument("--output-dir", default="outputs")
    run.add_argument("--cache-dir", default="cache")
    run.add_argument("--start-date", default="2021-01-01")
    run.add_argument("--end-date", default="2025-12-31")
    run.add_argument("--min-chars", type=int, default=20)
    run.add_argument("--min-tokens", type=int, default=4)
    run.add_argument("--classify-model", default="deepseek-chat")
    run.add_argument("--insight-model", default="deepseek-reasoner")
    run.add_argument("--max-concurrency", type=int, default=6)
    run.add_argument("--timeout-sec", type=int, default=60)
    run.add_argument("--classification-prompt", default="prompts/classification_prompt.md")
    run.add_argument("--insight-prompt", default="prompts/insight_prompt.md")
    run.add_argument("--qa-per-dimension", type=int, default=40)
    run.add_argument("--skip-api", action="store_true")

    qa = sub.add_parser("qa-score", help="Score QA annotated file")
    qa.add_argument("--qa-labeled-file", required=True)
    qa.add_argument("--output", default="outputs/qa_score.json")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        run_pipeline(args)
    elif args.command == "qa-score":
        run_qa_score(args)


if __name__ == "__main__":
    main()
