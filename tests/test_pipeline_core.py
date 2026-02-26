import pandas as pd

from pipeline.cleaning import CleanConfig, clean_reviews, is_english_like
from pipeline.io_excel import infer_game_platform


def test_infer_game_platform():
    g, p = infer_game_platform("万国觉醒+all featured reviews+Google play.xlsx")
    assert g == "万国觉醒"
    assert p == "google_play"


def test_is_english_like():
    assert is_english_like("This game has great controls and clear tutorial")
    assert not is_english_like("增加中文字幕，不然看不懂剧情")


def test_clean_time_window_and_short_filter():
    df = pd.DataFrame(
        [
            {
                "source_file": "a.xlsx",
                "game": "g",
                "platform": "apple_store",
                "review_id": "1",
                "submission_date": "2021-01-01T00:00:00+00:00",
                "review_language": "en",
                "rating": 5,
                "title": "",
                "review_text": "This is a solid tutorial and easy to start with.",
                "app_id": "",
                "app_name": "",
                "permalink": "",
                "review_uid": "apple_store:1",
            },
            {
                "source_file": "a.xlsx",
                "game": "g",
                "platform": "apple_store",
                "review_id": "2",
                "submission_date": "2026-01-01T00:00:00+00:00",
                "review_language": "en",
                "rating": 5,
                "title": "",
                "review_text": "This review should be dropped by date window.",
                "app_id": "",
                "app_name": "",
                "permalink": "",
                "review_uid": "apple_store:2",
            },
            {
                "source_file": "a.xlsx",
                "game": "g",
                "platform": "apple_store",
                "review_id": "3",
                "submission_date": "2022-01-01T00:00:00+00:00",
                "review_language": "en",
                "rating": 5,
                "title": "",
                "review_text": "Great game",
                "app_id": "",
                "app_name": "",
                "permalink": "",
                "review_uid": "apple_store:3",
            },
        ]
    )

    cleaned, report = clean_reviews(df, CleanConfig())
    assert len(cleaned) == 1
    assert report["dropped_out_of_time_window"] == 1
    assert report["dropped_low_info"] == 1
