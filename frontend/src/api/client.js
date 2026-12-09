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
    throw new Error(msg);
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
    throw new Error('Authentication failed');
  }
  const data = await res.json();
  const user = { username, name: data.reviewer_name, role: data.role };
  setAuthSession(data.access_token, user);
  return user;
}

export async function ensureDemoAuth() {
  if (getStoredToken()) {
    try {
      const me = await apiFetch('/api/v1/auth/me');
      return me;
    } catch {
      // token expired; re-login below
    }
  }
  return loginReviewer('senior.reviewer@veridoc.bank', 'reviewer123');
}

export function artifactUrl(docId, kind) {
  const token = encodeURIComponent(getStoredToken());
  return `/api/v1/documents/${docId}/artifacts/${kind}?token=${token}`;
}

export const api = {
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
    return apiFetch('/api/v1/documents/upload?wait=true', { method: 'POST', body: form });
  },
  listSamples: () => apiFetch('/api/v1/documents/samples/list'),
  analyzeSample: (sampleName) =>
    apiFetch(`/api/v1/documents/samples/${encodeURIComponent(sampleName)}`, { method: 'POST' }),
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
