import { createExtractionModel, GRAPH_CONCURRENCY } from './config.js';
import { withRetry } from './retry.js';
import { createLimiter } from './utils/limiter.js';

// One limit for all graph builds running on this server, so several PDFs
// building graphs at once do not multiply the number of parallel LLM calls
// (which triggered provider rate limits).
const extractionLimit = createLimiter(GRAPH_CONCURRENCY);

/**
 * Run one entity-extraction prompt. Returns the parsed JSON, or null when the
 * call still fails after retries (callers count these as failed batches).
 */
export async function extractEntitiesBatch(prompt, model) {
    const m = model || createExtractionModel();
    const result = await withRetry(
        () => extractionLimit(async () => {
            const res = await m.invoke(prompt);
            const raw = typeof res.content === 'string' ? res.content : (Array.isArray(res.content) ? res.content.map(c => c.text || c).join('') : String(res.content));
            const cleaned = raw.replace(/```json/gi, '').replace(/```/g, '').trim();
            // Tolerate surrounding prose by extracting the first JSON object.
            const jsonText = cleaned.match(/\{[\s\S]*\}/)?.[0] ?? cleaned;
            try {
                return JSON.parse(jsonText);
            } catch {
                throw Object.assign(new Error('Invalid JSON from extraction model'), { retryable: true });
            }
        }),
        // Longer backoff than interactive calls: rate limits (429) during bulk
        // extraction usually clear within tens of seconds.
        { label: 'Entity extraction (batch)', maxAttempts: 5, baseDelayMs: 2000 }
    );
    if (!result.ok) {
        console.warn('Batch entity extraction failed:', result.message);
        return null;
    }
    return result.value;
}
