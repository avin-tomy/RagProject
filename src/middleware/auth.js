import jwt from 'jsonwebtoken';
import { getJwtSecret } from '../config.js';

export function signToken(user) {
    return jwt.sign({ id: user._id.toString(), email: user.email }, getJwtSecret(), { expiresIn: '7d' });
}

export function authMiddleware(req, res, next) {
    const header = req.headers.authorization || '';
    const token = header.startsWith('Bearer ') ? header.slice(7) : null;
    if (!token) return res.status(401).json({ error: 'Missing token' });
    try {
        req.user = jwt.verify(token, getJwtSecret());
        next();
    } catch {
        return res.status(401).json({ error: 'Invalid or expired token' });
    }
}
