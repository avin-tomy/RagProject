/**
 * Fixed-window rate limiter (in memory, per server instance).
 *
 * Every question costs several paid model calls, and login is a target for
 * password guessing, so both are limited per user / per IP.
 *
 *   router.post('/', rateLimit({ windowMs: 60_000, max: 10, key: (req) => req.user.id }), handler)
 *
 * @param {{
 *   windowMs: number,
 *   max: number,
 *   key?: (req) => string,
 *   message?: string | ((retryAfterSec: number) => string),
 *   now?: () => number,
 * }} options
 */
export function rateLimit({ windowMs, max, key = (req) => req.ip, message, now = () => Date.now() }) {
    const hits = new Map(); // key -> { count, resetAt }
    let lastSweep = now();

    function sweep(t) {
        if (t - lastSweep < windowMs) return;
        lastSweep = t;
        for (const [k, v] of hits) if (v.resetAt <= t) hits.delete(k);
    }

    return function rateLimitMiddleware(req, res, next) {
        const t = now();
        sweep(t);
        const k = String(key(req) ?? 'unknown');
        let entry = hits.get(k);
        if (!entry || entry.resetAt <= t) {
            entry = { count: 0, resetAt: t + windowMs };
            hits.set(k, entry);
        }
        entry.count++;
        if (entry.count <= max) return next();

        const retryAfter = Math.max(1, Math.ceil((entry.resetAt - t) / 1000));
        res.set('Retry-After', String(retryAfter));
        const text = typeof message === 'function'
            ? message(retryAfter)
            : message || `Too many requests. Please try again in ${formatWait(retryAfter)}.`;
        return res.status(429).json({ error: text });
    };
}

export function formatWait(seconds) {
    if (seconds < 90) return `${seconds} seconds`;
    if (seconds < 90 * 60) return `${Math.ceil(seconds / 60)} minutes`;
    return `${Math.ceil(seconds / 3600)} hours`;
}
