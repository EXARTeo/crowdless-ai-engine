/**
 * AI-augmented recommendation engine — drop-in async wrapper around scoreVenues().
 *
 * scoreVenuesWithAI() has an identical return type to scoreVenues() and can be
 * wired into Crowdless components with zero changes to any other file.
 *
 * When the AI service is unavailable, penalties default to zero and the function
 * degrades transparently to the standard Crowdless scoring.
 */

import type { BusynessPreference, Venue } from '../../Crowdless/src/types/index.d';
import { scoreVenues, ScoredVenue } from '../../Crowdless/src/utils/recommendationEngine';
import { getWeekdayOccupancy, jsDayToWeekday } from '../../Crowdless/src/utils/weekdayData';
import { penaltyClient } from './penalty_client';

// ── Observation builder ──────────────────────────────────────────────────────

const N_VENUES = 91;
const OBS_DIM = 233;
const CATEGORIES = [
  'cafe', 'restaurant', 'bar', 'museum', 'park',
  'gym', 'shop', 'pharmacy', 'supermarket',
] as const;

type Category = typeof CATEGORIES[number];

function buildObservation(
  venues: Venue[],
  hour: number,
  dayOfWeek: number,    // 0=Mon … 6=Sun
  navCounts: Float32Array,  // length N_VENUES — filled externally or zeroed
): Float32Array {
  const obs = new Float32Array(OBS_DIM);
  const PEAK_HOURS = new Set([8, 9, 12, 13, 18, 19, 20]);

  // [0:91] normalised occupancy
  for (let i = 0; i < venues.length && i < N_VENUES; i++) {
    const dayOcc = getWeekdayOccupancy(venues[i], dayOfWeek);
    obs[i] = dayOcc[hour] / 100.0;
  }

  // [91:182] normalised navigation counts
  for (let i = 0; i < N_VENUES; i++) {
    obs[91 + i] = Math.min(navCounts[i] / 50.0, 1.0);
  }

  // [182:188] time features
  obs[182] = Math.sin((2 * Math.PI * hour) / 24);
  obs[183] = Math.cos((2 * Math.PI * hour) / 24);
  obs[184] = Math.sin((2 * Math.PI * dayOfWeek) / 7);
  obs[185] = Math.cos((2 * Math.PI * dayOfWeek) / 7);
  obs[186] = PEAK_HOURS.has(hour) ? 1.0 : 0.0;
  obs[187] = dayOfWeek >= 5 ? 1.0 : 0.0;

  // [188:233] category stats — 9 × 5
  let base = 188;
  for (const cat of CATEGORIES) {
    const catVenues = venues.filter(v => v.category === cat);
    if (catVenues.length === 0) { base += 5; continue; }

    const occs = catVenues.map(v => getWeekdayOccupancy(v, dayOfWeek)[hour]);
    const mean = occs.reduce((a, b) => a + b, 0) / occs.length / 100.0;
    const variance = occs.reduce((s, o) => s + (o / 100 - mean) ** 2, 0) / occs.length;
    const std = Math.sqrt(variance);
    const venueFrac = catVenues.length / N_VENUES;
    const overcrowdedFrac = occs.filter(o => o >= 75).length / catVenues.length;
    const quietFrac = occs.filter(o => o < 40).length / catVenues.length;

    obs[base]     = mean;
    obs[base + 1] = std;
    obs[base + 2] = venueFrac;
    obs[base + 3] = overcrowdedFrac;
    obs[base + 4] = quietFrac;
    base += 5;
  }

  return obs;
}

// ── Main API ─────────────────────────────────────────────────────────────────

/**
 * Score venues using the AI-augmented engine.
 *
 * Same signature and return type as scoreVenues() — a drop-in async replacement.
 * Penalty inference is attempted with a 50 ms timeout; failures are silent and
 * fall back to zero penalties (standard scoring).
 *
 * @param venues         Full venue list (all 91)
 * @param selectedHour   Current hour (0–23)
 * @param userLat        User latitude
 * @param userLng        User longitude
 * @param preference     User's busyness preference
 * @param maxResults     Max venues to return (default 10)
 * @param navCounts      Optional nav-count vector for AI context (zeros if omitted)
 */
export async function scoreVenuesWithAI(
  venues: Venue[],
  selectedHour: number,
  userLat: number,
  userLng: number,
  preference: BusynessPreference,
  maxResults = 10,
  navCounts: Float32Array = new Float32Array(N_VENUES),
): Promise<ScoredVenue[]> {
  const now = new Date();
  const dayOfWeek = jsDayToWeekday(now.getDay());

  // Build observation and get AI penalties
  const observation = buildObservation(venues, selectedHour, dayOfWeek, navCounts);
  const penalties = await penaltyClient.infer(observation);

  // Apply penalties: create adjusted venue list with modified effective occupancy
  // We subtract the penalty from the total score after standard scoring
  const baseScored = scoreVenues(venues, selectedHour, userLat, userLng, preference, venues.length);

  // Apply penalty and re-sort
  const adjusted = baseScored.map((sv) => {
    const venueIdx = venues.indexOf(sv.venue);
    const penalty = venueIdx >= 0 ? penalties[venueIdx] : 0;
    return {
      ...sv,
      score: Math.max(0, sv.score - penalty),
    };
  });

  adjusted.sort((a, b) => b.score - a.score || a.distKm - b.distKm);
  return adjusted.slice(0, maxResults);
}
