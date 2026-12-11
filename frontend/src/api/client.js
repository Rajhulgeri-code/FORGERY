const TOKEN_KEY = 'veridoc_auth_token';
const USER_KEY = 'veridoc_auth_user';

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY) || '';
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function setAuthSession(token, user) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuthSession() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

async function apiFetch(path, options = {}) {
  const token = getStoredToken();
  const headers = { ...(options.headers || {}) };
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      // ignore
    }
    const error = new Error(msg);
    error.status = res.status;
    throw error;
  }
  return res.json();
}

export async function loginReviewer(username, password) {
  const res = await fetch('/api/v1/auth/token', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    let message = 'Authentication failed.';
    try {
      const data = await res.json();
      message = data.detail || message;
    } catch {
      // Keep the generic message when the server does not return JSON.
    }
    throw new Error(message);
  }
  const data = await res.json();
  const user = { username, name: data.reviewer_name, role: data.role };
  setAuthSession(data.access_token, user);
  return user;
}

export async function restoreAuthSession() {
  if (!getStoredToken()) return null;
  try {
    const me = await apiFetch('/api/v1/auth/me');
    setAuthSession(getStoredToken(), me);
    return me;
  } catch (error) {
    if (error.status === 401) {
      clearAuthSession();
      return null;
    }
    throw error;
  }
}

export function artifactUrl(docId, kind) {
  const token = encodeURIComponent(getStoredToken());
  return `/api/v1/documents/${docId}/artifacts/${kind}?token=${token}`;
}

export const api = {
  getHealth: () => apiFetch('/api/v1/health'),
  getMetrics: () => apiFetch('/api/v1/review/metrics'),
  listDocuments: (params = {}) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v) q.set(k, v);
    });
    const qs = q.toString();
    return apiFetch(`/api/v1/documents${qs ? `?${qs}` : ''}`);
  },
  getDocument: (docId) => apiFetch(`/api/v1/documents/${docId}`),
  uploadDocument: (file) => {
    const form = new FormData();
    form.append('file', file);
    return apiFetch('/api/v1/documents/upload?wait=false', { method: 'POST', body: form });
  },
  getReviewQueue: (includeResolved = false) =>
    apiFetch(`/api/v1/review/queue?include_resolved=${includeResolved}`),
  submitDecision: (docId, decision, remarks) =>
    apiFetch(`/api/v1/review/${docId}/decision`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decision, remarks }),
    }),
  getAuditLogs: (documentId = '') =>
    apiFetch(`/api/v1/review/audit-logs${documentId ? `?document_id=${encodeURIComponent(documentId)}` : ''}`),
  getEvaluationSummary: () => apiFetch('/api/v1/evaluation/summary'),
};
