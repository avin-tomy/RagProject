import { createContext, useContext, useState, useCallback } from 'react';

const AuthContext = createContext(null);
const TOKEN_KEY = 'rag_token';
const USER_KEY = 'rag_user';

function readStoredSession() {
  try {
    const token = localStorage.getItem(TOKEN_KEY);
    const user = JSON.parse(localStorage.getItem(USER_KEY) || 'null');
    return token && user ? { token, user } : { token: null, user: null };
  } catch {
    return { token: null, user: null };
  }
}

export function AuthProvider({ children }) {
  const [session, setSession] = useState(readStoredSession);
  // Shown on the login page, e.g. after the session expired.
  const [notice, setNotice] = useState('');

  const saveSession = (token, user) => {
    try {
      localStorage.setItem(TOKEN_KEY, token);
      localStorage.setItem(USER_KEY, JSON.stringify(user));
    } catch { /* private mode: the session lasts until the tab closes */ }
    setSession({ token, user });
    setNotice('');
  };

  const logout = useCallback((message = '') => {
    try {
      localStorage.removeItem(TOKEN_KEY);
      localStorage.removeItem(USER_KEY);
    } catch { /* ignore */ }
    setSession({ token: null, user: null });
    setNotice(message);
  }, []);

  /** Called when the server rejects the token (expired or invalid). */
  const expireSession = useCallback(() => {
    logout('Your session has expired. Please sign in again.');
  }, [logout]);

  const authenticate = async (path, body) => {
    try {
      const res = await fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) return { ok: false, error: data.error || 'Request failed' };
      saveSession(data.token, data.user);
      return { ok: true };
    } catch {
      return { ok: false, error: 'Network error. Please check your connection.' };
    }
  };

  const signup = (name, email, password) => authenticate('/api/auth/signup', { name, email, password });
  const login = (email, password) => authenticate('/api/auth/login', { email, password });

  const authFetch = useCallback(async (path, opts = {}) => {
    const res = await fetch(path, {
      ...opts,
      headers: { ...(opts.headers || {}), Authorization: `Bearer ${session.token}` },
    });
    if (res.status === 401) expireSession();
    return res;
  }, [session.token, expireSession]);

  const value = {
    user: session.user,
    token: session.token,
    notice,
    signup,
    login,
    logout,
    expireSession,
    authFetch,
  };
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  return useContext(AuthContext);
}
