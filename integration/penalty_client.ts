/**
 * PenaltyClient — calls the FastAPI /penalty endpoint with a strict 50 ms timeout.
 * Falls back to zero penalties on any failure (network error, timeout, server down).
 *
 * Zero-penalty fallback means the recommendation engine degrades gracefully to
 * the standard Crowdless scoring when the AI service is unavailable.
 */

const PENALTY_URL = 'http://localhost:8000/penalty';
const TIMEOUT_MS = 50;
const N_VENUES = 91;
const OBS_DIM = 233;

/** Cached zero-penalty array — returned on any failure path. */
const ZERO_PENALTIES = new Float32Array(N_VENUES);

export class PenaltyClient {
  private readonly url: string;
  private readonly timeoutMs: number;

  constructor(url = PENALTY_URL, timeoutMs = TIMEOUT_MS) {
    this.url = url;
    this.timeoutMs = timeoutMs;
  }

  /**
   * Infer penalty scores from the AI engine.
   *
   * @param observation  233-element observation vector (Float32Array or number[])
   * @returns            91-element penalty vector (Float32Array), zeros on failure
   */
  async infer(observation: Float32Array | number[]): Promise<Float32Array> {
    if (observation.length !== OBS_DIM) {
      console.warn(
        `[PenaltyClient] Expected ${OBS_DIM}-dim observation, got ${observation.length}`,
      );
      return ZERO_PENALTIES;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);

    try {
      const response = await fetch(this.url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ observation: Array.from(observation) }),
        signal: controller.signal,
      });

      if (!response.ok) {
        console.warn(`[PenaltyClient] Server returned ${response.status}`);
        return ZERO_PENALTIES;
      }

      const data = (await response.json()) as { penalties: number[] };
      return new Float32Array(data.penalties);
    } catch (err) {
      if ((err as Error).name === 'AbortError') {
        console.warn('[PenaltyClient] Request timed out, using zero penalties');
      } else {
        console.warn('[PenaltyClient] Fetch failed:', (err as Error).message);
      }
      return ZERO_PENALTIES;
    } finally {
      clearTimeout(timer);
    }
  }
}

/** Singleton instance — reuse across calls. */
export const penaltyClient = new PenaltyClient();
