"""
Loads venues from data/venues.json and applies weekday-factor logic
matching ../Crowdless/src/utils/weekdayData.ts:getWeekdayOccupancy().
"""
import json
import math
from pathlib import Path
from typing import Any

_DATA_DIR = Path(__file__).parent.parent.parent / "data"

# Matches WEEKDAY_FACTORS in weekdayData.ts (index 0=Mon, 6=Sun)
WEEKDAY_FACTORS: dict[str, list[float]] = {
    "cafe":        [1.0, 1.0, 1.05, 1.05, 1.15, 1.25, 0.90],
    "restaurant":  [1.0, 0.95, 0.95, 1.05, 1.30, 1.35, 1.15],
    "bar":         [1.0, 0.70, 0.75, 0.90, 1.40, 1.50, 0.80],
    "museum":      [1.0, 1.00, 1.00, 1.00, 1.15, 1.35, 1.25],
    "park":        [1.0, 1.00, 1.00, 1.00, 1.10, 1.30, 1.25],
    "gym":         [1.0, 1.05, 1.00, 0.95, 0.85, 0.60, 0.50],
    "shop":        [1.0, 1.00, 1.00, 1.05, 1.20, 1.30, 0.40],
    "pharmacy":    [1.0, 1.00, 1.00, 1.00, 0.90, 0.50, 0.00],
    "supermarket": [1.0, 1.00, 1.00, 1.05, 1.15, 1.30, 0.70],
}

LATE_SHIFT_CATEGORIES = {"bar", "restaurant"}
LATE_SHIFT_HOURS = 2


def _shift_late(base: list[int], hours: int) -> list[int]:
    """Shift occupancy array N hours later (wrapping around midnight)."""
    out = [0] * 24
    for h in range(24):
        out[(h + hours) % 24] = base[h]
    return out


def get_weekday_occupancy(venue: dict[str, Any], day_of_week: int) -> list[int]:
    """
    Return the 24-hour occupancy array for a venue on the given day.
    day_of_week: 0=Monday … 6=Sunday (same as TypeScript).
    Mirrors getWeekdayOccupancy() from weekdayData.ts (synthetic path only,
    since weekdayOverrides data stays in the TS app).
    """
    category = venue["category"]
    factor = WEEKDAY_FACTORS.get(category, [1.0] * 7)[day_of_week]

    should_shift = (
        category in LATE_SHIFT_CATEGORIES and day_of_week in (4, 5)
    )
    base: list[int] = venue["occupancy"]
    if should_shift:
        base = _shift_late(base, LATE_SHIFT_HOURS)

    return [min(100, round(v * factor)) for v in base]


def load_venues(path: Path | None = None) -> list[dict[str, Any]]:
    """Load and return the venues list from venues.json."""
    if path is None:
        path = _DATA_DIR / "venues.json"
    with open(path) as f:
        return json.load(f)
