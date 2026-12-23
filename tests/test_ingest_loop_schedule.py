"""Schedule helpers for `omozo ingest-loop --at HH:MM`."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from omozo.main import parse_at, seconds_until_next_run

BERLIN = ZoneInfo("Europe/Berlin")


def test_parse_at_accepts_valid_times():
    assert parse_at("01:00") == (1, 0)
    assert parse_at("00:00") == (0, 0)
    assert parse_at("23:59") == (23, 59)
    assert parse_at("1:05") == (1, 5)


@pytest.mark.parametrize(
    "bad", ["", "1", "01", "01:60", "24:00", "25:30", "-1:00", "01:00:00", "ab:cd"]
)
def test_parse_at_rejects_invalid_times(bad):
    with pytest.raises(ValueError, match="--at"):
        parse_at(bad)


def test_waits_until_later_today():
    now = datetime(2026, 12, 23, 0, 30, tzinfo=BERLIN)
    assert seconds_until_next_run(now, 1, 0, "Europe/Berlin") == 1800.0


def test_rolls_over_to_next_day_after_target():
    now = datetime(2026, 12, 23, 15, 0, tzinfo=BERLIN)
    assert seconds_until_next_run(now, 1, 0, "Europe/Berlin") == 10 * 3600.0


def test_exactly_at_target_waits_a_full_day():
    now = datetime(2026, 12, 23, 1, 0, tzinfo=BERLIN)
    assert seconds_until_next_run(now, 1, 0, "Europe/Berlin") == 24 * 3600.0


def test_naive_now_is_treated_as_local_wall_clock():
    now = datetime(2026, 12, 23, 0, 30)  # no tzinfo
    assert seconds_until_next_run(now, 1, 0, "Europe/Berlin") == 1800.0


def test_dst_spring_forward():
    # 2026-03-29: clocks jump 02:00 -> 03:00; 01:00 still exists (CET).
    now = datetime(2026, 3, 29, 0, 30, tzinfo=BERLIN)
    assert seconds_until_next_run(now, 1, 0, "Europe/Berlin") == 1800.0


def test_dst_fall_back():
    # 2026-10-25 02:30 CET (second occurrence, after fallback) -> next
    # 01:00 is Oct 26, 22.5h later.
    now = datetime(2026, 10, 25, 2, 30, tzinfo=BERLIN)
    assert seconds_until_next_run(now, 1, 0, "Europe/Berlin") == 22.5 * 3600.0
