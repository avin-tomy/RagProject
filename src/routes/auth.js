import express from 'express';
import bcrypt from 'bcryptjs';
import jwt from 'jsonwebtoken';
import { User } from '../models/User.js';
import { authMiddleware } from '../middleware/auth.js';
import { generateIndexName } from '../utils/indexName.js';

/** /api/auth: sign up, log in, current user. */
export function createAuthRouter({ jwtSecret }) {
    const router = express.Router();

    const signToken = (user) =>
        jwt.sign({ id: user._id.toString(), email: user.email }, jwtSecret, { expiresIn: '7d' });

    router.post('/signup', async (req, res) => {
        try {
            const { name, email, password } = req.body || {};
            if (!name || !email || !password) return res.status(400).json({ error: 'name, email, password required' });
            if (password.length < 6) return res.status(400).json({ error: 'Password must be at least 6 characters' });

            const exists = await User.findOne({ email: email.toLowerCase() });
            if (exists) return res.status(409).json({ error: 'An account with this email already exists' });

            const passwordHash = await bcrypt.hash(password, 10);
            // Per-user key: Pinecone namespace and Neo4j indexName.
            const pineconeIndexName = generateIndexName();
            const user = await User.create({ name, email, passwordHash, pineconeIndexName });
            res.json({ token: signToken(user), user: { id: user._id, name: user.name, email: user.email } });
        } catch (err) {
            console.error('Signup error:', err);
            res.status(500).json({ error: err.message || 'Signup failed' });
        }
    });

    router.post('/login', async (req, res) => {
        try {
            const { email, password } = req.body || {};
            const user = await User.findOne({ email: (email || '').toLowerCase() });
            if (!user) return res.status(401).json({ error: 'Invalid email or password' });
            const ok = await bcrypt.compare(password || '', user.passwordHash);
            if (!ok) return res.status(401).json({ error: 'Invalid email or password' });
            res.json({ token: signToken(user), user: { id: user._id, name: user.name, email: user.email } });
        } catch (err) {
            console.error('Login error:', err);
            res.status(500).json({ error: err.message || 'Login failed' });
        }
    });

    router.get('/me', authMiddleware, async (req, res) => {
        try {
            const user = await User.findById(req.user.id).select('-passwordHash');
            if (!user) return res.status(404).json({ error: 'User not found' });
            res.json({ user: { id: user._id, name: user.name, email: user.email } });
        } catch (err) {
            res.status(500).json({ error: err.message });
        }
    });

    return router;
}
