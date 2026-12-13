import express from 'express';
import bcrypt from 'bcryptjs';
import { User } from '../models/User.js';
import { authMiddleware, signToken } from '../middleware/auth.js';
import { rateLimit } from '../middleware/rateLimit.js';
import { generateTenantKey } from '../utils/tenantKey.js';
import { AUTH_ATTEMPTS_PER_15_MIN, SIGNUPS_PER_IP_PER_DAY } from '../config.js';
import { logger } from '../utils/logger.js';

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const MIN_PASSWORD = 8;
const MAX_PASSWORD = 200; // bcrypt only reads the first 72 bytes anyway

const publicUser = (user) => ({ id: user._id, name: user.name, email: user.email });
const asString = (v) => (typeof v === 'string' ? v.trim() : '');

/** /api/auth: sign up, log in, current user. */
export function createAuthRouter() {
    const router = express.Router();

    // Password guessing: limit attempts per IP address.
    const authAttempts = rateLimit({
        windowMs: 15 * 60 * 1000,
        max: AUTH_ATTEMPTS_PER_15_MIN,
        message: (s) => `Too many attempts. Please try again in ${Math.ceil(s / 60)} minutes.`,
    });
    // Mass account creation (each account can spend model calls).
    const signups = rateLimit({
        windowMs: 24 * 60 * 60 * 1000,
        max: SIGNUPS_PER_IP_PER_DAY,
        message: 'Too many accounts created from this network today. Please try again tomorrow.',
    });

    router.post('/signup', authAttempts, signups, async (req, res) => {
        const name = asString(req.body?.name);
        const email = asString(req.body?.email).toLowerCase();
        const password = typeof req.body?.password === 'string' ? req.body.password : '';
        if (!name || !email || !password) return res.status(400).json({ error: 'Name, email and password are required' });
        if (name.length > 100) return res.status(400).json({ error: 'Name is too long' });
        if (!EMAIL_PATTERN.test(email) || email.length > 254) return res.status(400).json({ error: 'Please enter a valid email address' });
        if (password.length < MIN_PASSWORD) return res.status(400).json({ error: `Password must be at least ${MIN_PASSWORD} characters` });
        if (password.length > MAX_PASSWORD) return res.status(400).json({ error: 'Password is too long' });

        try {
            if (await User.exists({ email })) {
                return res.status(409).json({ error: 'An account with this email already exists' });
            }
            const passwordHash = await bcrypt.hash(password, 10);
            const user = await User.create({ name, email, passwordHash, tenantKey: generateTenantKey() });
            res.json({ token: signToken(user), user: publicUser(user) });
        } catch (err) {
            // Two signups with the same email at once: the unique index rejects one.
            if (err?.code === 11000) return res.status(409).json({ error: 'An account with this email already exists' });
            logger.error('Signup error:', err);
            res.status(500).json({ error: 'Signup failed' });
        }
    });

    router.post('/login', authAttempts, async (req, res) => {
        const email = asString(req.body?.email).toLowerCase();
        const password = typeof req.body?.password === 'string' ? req.body.password : '';
        if (!email || !password) return res.status(400).json({ error: 'Email and password are required' });
        try {
            const user = await User.findOne({ email });
            const ok = user && await bcrypt.compare(password, user.passwordHash);
            if (!ok) return res.status(401).json({ error: 'Invalid email or password' });
            res.json({ token: signToken(user), user: publicUser(user) });
        } catch (err) {
            logger.error('Login error:', err);
            res.status(500).json({ error: 'Login failed' });
        }
    });

    router.get('/me', authMiddleware, async (req, res) => {
        try {
            const user = await User.findById(req.user.id).select('-passwordHash');
            if (!user) return res.status(404).json({ error: 'User not found' });
            res.json({ user: publicUser(user) });
        } catch (err) {
            logger.error('Auth check error:', err);
            res.status(500).json({ error: 'Could not load the account' });
        }
    });

    return router;
}
