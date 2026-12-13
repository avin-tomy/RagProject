/**
 * Minimal levelled logger. LOG_LEVEL = debug | info (default) | warn | error.
 *
 * Step-by-step progress (search queries, tool calls, batches) is `debug`, so
 * production logs do not fill up with users' questions and document text.
 */
const LEVELS = { debug: 10, info: 20, warn: 30, error: 40 };

function threshold() {
    return LEVELS[String(process.env.LOG_LEVEL || 'info').trim().toLowerCase()] ?? LEVELS.info;
}

export const logger = {
    debug: (...args) => { if (threshold() <= LEVELS.debug) console.log(...args); },
    info: (...args) => { if (threshold() <= LEVELS.info) console.log(...args); },
    warn: (...args) => { if (threshold() <= LEVELS.warn) console.warn(...args); },
    error: (...args) => console.error(...args),
};
