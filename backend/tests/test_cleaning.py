"""Unit tests for timestamp decoding, availability JSON parsing, validation, and Parquet I/O."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from app.engine.cleaning import (
    RAW_DATA_DIR,
    clean_orders,
    clean_volunteers,
    compute_urgency_score,
    decode_hhmm_time,
    load_clean_data,
    parse_availability,
    run_cleaning_pipeline,
)
from data.raw.fetch_data import verify_checksums


class TestDecodeHhmmTime:
    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [
            (0, dt.time(0, 0)),
            (5, dt.time(0, 5)),
            (59, dt.time(0, 59)),
            (800, dt.time(8, 0)),
            (905, dt.time(9, 5)),
            (1700, dt.time(17, 0)),
            (2359, dt.time(23, 59)),
            ("0930", dt.time(9, 30)),
            (" 800 ", dt.time(8, 0)),
            (900.0, dt.time(9, 0)),
        ],
    )
    def test_valid_timestamps(self, raw_value: object, expected: dt.time) -> None:
        assert decode_hhmm_time(raw_value) == expected

    @pytest.mark.parametrize(
        "bad_value",
        [
            -100,
            960,
            1299,
            2400,
            2500,
            900.5,
            float("nan"),
            None,
            True,
            "",
            "abc",
        ],
    )
    def test_invalid_timestamps_raise(self, bad_value: object) -> None:
        with pytest.raises(ValueError):
            decode_hhmm_time(bad_value)


class TestParseAvailability:
    def test_single_interval(self) -> None:
        assert parse_availability("[[800,1200]]") == [(dt.time(8, 0), dt.time(12, 0))]

    def test_multiple_intervals_and_whitespace(self) -> None:
        result = parse_availability("[[0, 30], [1405, 1845]]")
        assert result == [
            (dt.time(0, 0), dt.time(0, 30)),
            (dt.time(14, 5), dt.time(18, 45)),
        ]

    def test_preparsed_list_and_empty_array(self) -> None:
        assert parse_availability([[1100, 1500]]) == [(dt.time(11, 0), dt.time(15, 0))]
        assert parse_availability("[]") == []

    @pytest.mark.parametrize(
        "bad_json",
        [
            "not-json",
            "{}",
            "[[800]]",
            "[[800, 1200, 1300]]",
            "[[1500, 1200]]",
            "[[1200, 1200]]",
            "[[800, 2400]]",
            None,
        ],
    )
    def test_invalid_availability_raises(self, bad_json: object) -> None:
        with pytest.raises(ValueError):
            parse_availability(bad_json)


class TestValidationAndPipeline:
    def test_urgency_score_monotonic_for_perishable(self) -> None:
        non_perishable = compute_urgency_score(False, dt.time(9, 0), dt.time(10, 0))
        long_window = compute_urgency_score(True, dt.time(9, 0), dt.time(17, 0))
        short_window = compute_urgency_score(True, dt.time(9, 0), dt.time(10, 0))
        zero_window = compute_urgency_score(True, dt.time(9, 0), dt.time(9, 0))

        assert non_perishable == 0.0
        assert 0.0 < long_window < short_window < zero_window == 1.0

    def test_order_validation_flags_and_drops(self) -> None:
        raw_orders = pd.DataFrame(
            [
                # Valid perishable order
                {
                    "RequestID": 1,
                    "Quantity": 2,
                    "Perishable": "true",
                    "P-Lat": 40.4,
                    "P-Lon": -79.9,
                    "P-ET": 900,
                    "P-LT": 1100,
                    "D-Lat": 40.42,
                    "D-Lon": -79.88,
                    "D-ET": 900,
                    "D-LT": 1700,
                },
                # Missing coordinate -> dropped
                {
                    "RequestID": 2,
                    "Quantity": 1,
                    "Perishable": "false",
                    "P-Lat": None,
                    "P-Lon": -79.9,
                    "P-ET": 900,
                    "P-LT": 1700,
                    "D-Lat": 40.42,
                    "D-Lon": -79.88,
                    "D-ET": 900,
                    "D-LT": 1700,
                },
                # Zero quantity -> dropped
                {
                    "RequestID": 3,
                    "Quantity": 0,
                    "Perishable": "false",
                    "P-Lat": 40.4,
                    "P-Lon": -79.9,
                    "P-ET": 900,
                    "P-LT": 1700,
                    "D-Lat": 40.42,
                    "D-Lon": -79.88,
                    "D-ET": 900,
                    "D-LT": 1700,
                },
                # Drop-off latest before pickup earliest -> dropped
                {
                    "RequestID": 4,
                    "Quantity": 1,
                    "Perishable": "true",
                    "P-Lat": 40.4,
                    "P-Lon": -79.9,
                    "P-ET": 1200,
                    "P-LT": 1500,
                    "D-Lat": 40.42,
                    "D-Lon": -79.88,
                    "D-ET": 900,
                    "D-LT": 1100,
                },
                # Soft anomaly: D-ET < P-ET but D-LT >= P-ET -> flagged and kept
                {
                    "RequestID": 5,
                    "Quantity": 3,
                    "Perishable": "false",
                    "P-Lat": 40.4,
                    "P-Lon": -79.9,
                    "P-ET": 1000,
                    "P-LT": 1500,
                    "D-Lat": 40.42,
                    "D-Lon": -79.88,
                    "D-ET": 900,
                    "D-LT": 1600,
                },
            ]
        )

        clean_df, report = clean_orders(raw_orders)
        assert report["raw_count"] == 5
        assert report["clean_count"] == 2
        assert report["dropped_count"] == 3
        assert list(clean_df["request_id"]) == [1, 5]
        assert report["issues"]["missing_or_invalid_coordinates"]["example_ids"] == [2]
        assert report["issues"]["non_positive_quantity"]["example_ids"] == [3]
        assert report["issues"]["dropoff_before_pickup_impossible"]["example_ids"] == [4]
        assert report["issues"]["dropoff_earliest_before_pickup_earliest"] == {
            "count": 1,
            "action": "flagged_kept",
            "example_ids": [5],
        }

    def test_parquet_round_trip_and_report(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        clean_dir = tmp_path / "clean"
        raw_dir.mkdir()

        pd.DataFrame(
            [
                {
                    "RequestID": 10,
                    "Quantity": 2,
                    "Perishable": "true",
                    "P-Lat": 40.4,
                    "P-Lon": -79.9,
                    "P-ET": 900,
                    "P-LT": 1100,
                    "D-Lat": 40.45,
                    "D-Lon": -79.85,
                    "D-ET": 930,
                    "D-LT": 1700,
                }
            ]
        ).to_csv(raw_dir / "foodgo-orders.csv", index=False)

        pd.DataFrame(
            [
                {
                    "VolunteerID": 7,
                    "Capacity": 4,
                    "S-Lat": 40.41,
                    "S-Lon": -79.95,
                    "E-Lat": 40.46,
                    "E-Lon": -79.91,
                    "Availability": "[[800,1200],[1300,1700]]",
                },
                {
                    "VolunteerID": 8,
                    "Capacity": 0,
                    "S-Lat": 40.41,
                    "S-Lon": -79.95,
                    "E-Lat": 40.46,
                    "E-Lon": -79.91,
                    "Availability": "[]",
                },
            ]
        ).to_csv(raw_dir / "foodgo-volunteers.csv", index=False)

        report = run_cleaning_pipeline(raw_dir=raw_dir, clean_dir=clean_dir)
        assert report["orders"]["clean_count"] == 1
        assert report["volunteers"]["clean_count"] == 1
        assert report["volunteers"]["dropped_count"] == 1

        report_json = json.loads((clean_dir / "data_quality_report.json").read_text())
        assert report_json["volunteers"]["issues"]["non_positive_capacity"]["example_ids"] == [8]
        assert report_json["volunteers"]["issues"]["empty_availability"]["example_ids"] == [8]

        orders_df, volunteers_df = load_clean_data(clean_dir)
        assert orders_df.loc[0, "pickup_earliest"] == dt.time(9, 0)
        assert volunteers_df.loc[0, "availability"] == [
            (dt.time(8, 0), dt.time(12, 0)),
            (dt.time(13, 0), dt.time(17, 0)),
        ]


class TestVendoredRawChecksums:
    def test_vendored_raw_csvs_match_checksums(self) -> None:
        verified = verify_checksums(RAW_DATA_DIR)
        assert set(verified.keys()) == {"foodgo-orders.csv", "foodgo-volunteers.csv"}

    def test_verify_checksums_fails_when_csv_changes(self, tmp_path: Path) -> None:
        for name in ("CHECKSUMS.txt", "foodgo-orders.csv", "foodgo-volunteers.csv"):
            shutil.copy2(RAW_DATA_DIR / name, tmp_path / name)

        with (tmp_path / "foodgo-orders.csv").open("a", encoding="utf-8") as fh:
            fh.write("\n")

        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            verify_checksums(tmp_path)
