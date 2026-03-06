"""
Python port of scoreVenues() from
../Crowdless/src/utils/recommendationEngine.ts

Exact same weights, thresholds, and rules as the TypeScript original.
Used both as the NPC scoring baseline and for the "no AI" comparison.
"""
from __future__ import annotations

import math
from typing import Any

from crowdless_ai.utils.haversine import distance_km

# Scoring weights — must match recommendationEngine.ts exactly
W_PROXIMITY = 30
W_DISCOUNT = 40
W_PREFERENCE = 30

MAX_DIST_KM = 12.0
MAX_DISCOUNT_DIST_KM = 5.0


def preference_score(occupancy: int, preference: str) -> float:
    """
    Returns 0.0–1.0 how well the occupancy matches the user's preference.
    Direct port of preferenceScore() from recommendationEngine.ts.
    """
    if preference == "quiet":
        if occupancy < 20:
            return 1.0
        if occupancy < 40:
            return 0.7
        if occupancy < 60:
            return 0.3
        return 0.05
    elif preference == "moderate":
        if 40 <= occupancy <= 65:
            return 1.0
        if 25 <= occupancy < 40:
            return 0.6
        if 65 < occupancy <= 80:
            return 0.5
        return 0.1
    elif preference == "busy":
        if occupancy >= 70:
            return 1.0
        if occupancy >= 55:
            return 0.7
        if occupancy >= 40:
            return 0.4
        return 0.1
    return 0.0


def score_venues(
    venues: list[dict[str, Any]],
    hour: int,
    user_lat: float,
    user_lng: float,
    preference: str,
    occupancy_override: list[int] | None = None,
) -> list[dict[str, Any]]:
    """
    Score and rank venues, returning a list of dicts with keys:
      venue, score, dist_km, has_discount

    occupancy_override: if provided, use these occupancy values instead
    of venue["occupancy"][hour].  Must be parallel to venues list.
    """
    scored = []

    for idx, venue in enumerate(venues):
        occ = (
            occupancy_override[idx]
            if occupancy_override is not None
            else venue["occupancy"][hour]
        )

        # Rule D: strictly filter closed venues
        if occ == 0:
            continue

        dist = distance_km(user_lat, user_lng, venue["lat"], venue["lng"])

        # Rule A: proximity (inverse distance, capped at MAX_DIST_KM)
        prox_ratio = max(0.0, 1.0 - dist / MAX_DIST_KM)
        prox_score = prox_ratio * W_PROXIMITY

        # Rule B: discount boost (only within MAX_DISCOUNT_DIST_KM)
        has_discount = venue.get("has_discount", False)
        discount_score = W_DISCOUNT if (has_discount and dist <= MAX_DISCOUNT_DIST_KM) else 0

        # Rule C: preference alignment
        pref_score = preference_score(occ, preference) * W_PREFERENCE

        total = prox_score + discount_score + pref_score
        scored.append({
            "venue": venue,
            "score": total,
            "dist_km": dist,
            "has_discount": has_discount,
            "venue_idx": idx,
            "occupancy": occ,
        })

    scored.sort(key=lambda x: (-x["score"], x["dist_km"]))
    return scored


def score_venues_with_penalty(
    venues: list[dict[str, Any]],
    hour: int,
    user_lat: float,
    user_lng: float,
    preference: str,
    penalties: list[float],
    occupancy_override: list[int] | None = None,
) -> list[dict[str, Any]]:
    """
    Same as score_venues() but subtracts penalty from each venue's score.
    adjusted_score[i] = max(0, base_score[i] - penalty[i])
    """
    scored = score_venues(
        venues, hour, user_lat, user_lng, preference, occupancy_override
    )
    for sv in scored:
        idx = sv["venue_idx"]
        sv["base_score"] = sv["score"]
        sv["score"] = max(0.0, sv["score"] - penalties[idx])

    scored.sort(key=lambda x: (-x["score"], x["dist_km"]))
    return scored
