"""
Parse ../Crowdless/src/data/mockVenues.ts with regex and export
data/venues.json — one-time data extraction script.
No Node.js required.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
CROWDLESS_ROOT = ROOT.parent / "Crowdless"
MOCK_VENUES_TS = CROWDLESS_ROOT / "src" / "data" / "mockVenues.ts"
OUT_FILE = ROOT / "data" / "venues.json"

# Weekday factors per category (mirrors weekdayData.ts)
WEEKDAY_FACTORS = {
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


def extract_venue_blocks(source: str) -> list[str]:
    """
    Split the TypeScript source into individual venue object blocks.
    Each block is the content between the outer braces of one venue.
    """
    blocks = []
    depth = 0
    start = -1
    in_block = False

    # Find the opening of the array
    array_start = source.find("export const mockVenues")
    if array_start == -1:
        array_start = 0

    i = array_start
    while i < len(source):
        ch = source[i]
        if ch == "{":
            if depth == 0 and not in_block:
                # Start of a new top-level block (venue object inside the array)
                # Check that we're inside the array (after the first '[')
                start = i
                in_block = True
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and in_block:
                blocks.append(source[start:i + 1])
                in_block = False
                start = -1
        i += 1

    # The first block is the array literal itself if no explicit array handling
    # Filter out very long blocks (they're the array wrapper)
    venue_blocks = [b for b in blocks if "id:" in b and "occupancy:" in b]
    return venue_blocks


def parse_venue(block: str) -> dict | None:
    """Parse a single venue block and return a dict, or None on failure."""
    def extract(key: str) -> str | None:
        # Handle both single-quoted and double-quoted values
        m = re.search(rf"\b{key}:\s*'([^']*)'", block)
        if m:
            return m.group(1)
        m = re.search(rf'\b{key}:\s*"([^"]*)"', block)
        return m.group(1) if m else None

    def extract_num(key: str) -> float | None:
        m = re.search(rf"\b{key}:\s*([\d.]+)", block)
        return float(m.group(1)) if m else None

    vid = extract("id")
    name = extract("name")
    category = extract("category")
    lat = extract_num("lat")
    lng = extract_num("lng")

    if not all([vid, name, category, lat is not None, lng is not None]):
        return None

    # Extract occupancy array
    occ_m = re.search(r"occupancy:\s*\[([^\]]+)\]", block)
    if not occ_m:
        return None
    occupancy = [int(x.strip()) for x in occ_m.group(1).split(",") if x.strip()]
    if len(occupancy) != 24:
        return None

    has_discount = "discount:" in block

    return {
        "id": vid,
        "name": name,
        "category": category,
        "lat": lat,
        "lng": lng,
        "occupancy": occupancy,
        "has_discount": has_discount,
        "weekday_factors": WEEKDAY_FACTORS.get(category, [1.0] * 7),
    }


def main() -> None:
    if not MOCK_VENUES_TS.exists():
        print(f"ERROR: {MOCK_VENUES_TS} not found", file=sys.stderr)
        sys.exit(1)

    source = MOCK_VENUES_TS.read_text(encoding="utf-8")
    blocks = extract_venue_blocks(source)
    venues = []
    for block in blocks:
        v = parse_venue(block)
        if v:
            venues.append(v)

    if len(venues) != 91:
        print(
            f"WARNING: expected 91 venues, parsed {len(venues)}. "
            "Check parsing if count is wrong.",
            file=sys.stderr,
        )

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(venues, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(venues)} venues to {OUT_FILE}")

    categories: dict[str, int] = {}
    for v in venues:
        categories[v["category"]] = categories.get(v["category"], 0) + 1
    for cat, cnt in sorted(categories.items()):
        print(f"  {cat:12s}: {cnt}")

    bad = [v["id"] for v in venues if len(v["occupancy"]) != 24]
    if bad:
        print(f"WARNING: venues with bad occupancy length: {bad}", file=sys.stderr)
    else:
        print("All occupancy arrays have 24 elements.")


if __name__ == "__main__":
    main()
