/**
 * In-process background job queue for indexing and graph builds.
 *
 * - At most `concurrency` jobs run at once on this server, and at most
 *   `perUserConcurrency` per user, so one user uploading many PDFs cannot
 *   starve everyone else or trigger provider rate limits.
 * - Jobs are picked first-in, first-out, skipping users who are at their
 *   per-user limit.
 * - A job id can only be queued once at a time (re-enqueueing is a no-op).
 *
 * The queue is in memory: on restart, the server re-enqueues unfinished work
 * from MongoDB (see recoverJobs in pdfJobs.js).
 */
export function createJobQueue({ concurrency = 2, perUserConcurrency = 1, logger = console } = {}) {
    const waiting = [];
    const running = new Map(); // id -> job
    const runningPerUser = new Map();

    function userRunning(userId) {
        return runningPerUser.get(userId) || 0;
    }

    function pump() {
        while (running.size < concurrency) {
            const idx = waiting.findIndex((j) => userRunning(j.userId) < perUserConcurrency);
            if (idx === -1) return;
            const [job] = waiting.splice(idx, 1);
            start(job);
        }
    }

    function start(job) {
        running.set(job.id, job);
        runningPerUser.set(job.userId, userRunning(job.userId) + 1);
        Promise.resolve()
            .then(() => job.run())
            .catch((err) => logger.error(`Job ${job.id} (${job.type}) failed:`, err?.message || err))
            .finally(() => {
                running.delete(job.id);
                const n = userRunning(job.userId) - 1;
                if (n > 0) runningPerUser.set(job.userId, n);
                else runningPerUser.delete(job.userId);
                job.resolve();
                pump();
            });
    }

    /**
     * @param {{ id: string, userId: string, type?: string, run: () => Promise<void> }} job
     * @returns {Promise<void>} resolves when the job has finished (or immediately if already queued)
     */
    function enqueue({ id, userId, type = 'job', run }) {
        const key = String(id);
        if (running.has(key) || waiting.some((j) => j.id === key)) return Promise.resolve();
        return new Promise((resolve) => {
            waiting.push({ id: key, userId: String(userId), type, run, resolve });
            pump();
        });
    }

    /** 1-based position among waiting jobs, or 0 if running / not queued. */
    function position(id) {
        const idx = waiting.findIndex((j) => j.id === String(id));
        return idx === -1 ? 0 : idx + 1;
    }

    function isQueued(id) {
        const key = String(id);
        return running.has(key) || waiting.some((j) => j.id === key);
    }

    function stats() {
        return { running: running.size, waiting: waiting.length, concurrency, perUserConcurrency };
    }

    return { enqueue, position, isQueued, stats };
}
