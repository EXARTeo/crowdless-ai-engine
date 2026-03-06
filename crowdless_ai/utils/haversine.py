"""
Haversine distance — exact Python port of distanceKm() from
../Crowdless/src/utils/recommendationEngine.ts
"""
import math


def distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Return the great-circle distance in km between two WGS-84 points."""
    R = 6371.0
    d_lat = (lat2 - lat1) * math.pi / 180.0
    d_lng = (lng2 - lng1) * math.pi / 180.0
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(lat1 * math.pi / 180.0)
        * math.cos(lat2 * math.pi / 180.0)
        * math.sin(d_lng / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
