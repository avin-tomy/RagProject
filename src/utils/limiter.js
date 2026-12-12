/**
 * Limit how many async tasks run at once.
 *
 *   const limit = createLimiter(4);
 *   await limit(() => callModel());
 */
export function createLimiter(maxConcurrent) {
    const max = Math.max(1, Number(maxConcurrent) || 1);
    let active = 0;
    const waiting = [];

    const next = () => {
        if (active >= max || waiting.length === 0) return;
        active++;
        const { task, resolve, reject } = waiting.shift();
        Promise.resolve()
            .then(task)
            .then(resolve, reject)
            .finally(() => {
                active--;
                next();
            });
    };

    const limit = (task) => new Promise((resolve, reject) => {
        waiting.push({ task, resolve, reject });
        next();
    });
    limit.stats = () => ({ active, waiting: waiting.length, max });
    return limit;
}
