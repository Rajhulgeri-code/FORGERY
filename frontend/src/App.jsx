import React, { useCallback, useEffect, useState } from 'react';
import { api, clearAuthSession, loginReviewer, restoreAuthSession } from './api/client';
import AuditLogView from './components/AuditLogView';
import EvaluationBenchmarks from './components/EvaluationBenchmarks';
import IntakeWorkbench from './components/IntakeWorkbench';
import ReviewQueue from './components/ReviewQueue';
import Sidebar from './components/Sidebar';
import TopKpiStrip from './components/TopKpiStrip';

export default function App() {
  const [ready, setReady] = useState(false);
  const [user, setUser] = useState(null);
  const [startupError, setStartupError] = useState('');
  const [health, setHealth] = useState(null);
  const [activeTab, setActiveTab] = useState('intake');
  const [metrics, setMetrics] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selectedDoc, setSelectedDoc] = useState(null);
  const [processingError, setProcessingError] = useState('');

  const refreshAll = useCallback(async (actor, keepDocId = null) => {
    const [docs, workspaceHealth] = await Promise.all([
      api.listDocuments({ limit: 50 }),
      api.getHealth(),
    ]);
    setHealth(workspaceHealth);
    setDocuments(docs);
    if (actor.role === 'SENIOR_REVIEWER' || actor.role === 'COMPLIANCE_OFFICER') {
      setMetrics(await api.getMetrics());
    } else {
      setMetrics(null);
    }
    const targetId = keepDocId || (docs[0]?.id ?? null);
    if (targetId) {
      const detail = await api.getDocument(targetId);
      setSelectedDoc(detail);
    } else {
      setSelectedDoc(null);
    }
  }, []);

  useEffect(() => {
    restoreAuthSession()
      .then(async (actor) => {
        if (actor) {
          setUser(actor);
          await refreshAll(actor);
        }
      })
      .catch((error) => setStartupError(error.message))
      .finally(() => setReady(true));
  }, [refreshAll]);

  useEffect(() => {
    if (!user || !selectedDoc || !['QUEUED', 'PROCESSING'].includes(selectedDoc.status)) return undefined;

    let active = true;
    let timeoutId;
    let retryCount = 0;
    const poll = async () => {
      try {
        const latest = await api.getDocument(selectedDoc.id);
        if (!active) return;
        retryCount = 0;
        setProcessingError('');
        setSelectedDoc(latest);
        if (latest.status === 'COMPLETED' || latest.status === 'FAILED') {
          await refreshAll(user, latest.id);
          return;
        }
        timeoutId = window.setTimeout(poll, 1200);
      } catch (error) {
        if (!active) return;
        retryCount += 1;
        if (retryCount >= 5) {
          setProcessingError(`Unable to check analysis progress: ${error.message}`);
          return;
        }
        timeoutId = window.setTimeout(poll, retryCount * 1000);
      }
    };

    timeoutId = window.setTimeout(poll, 500);
    return () => {
      active = false;
      window.clearTimeout(timeoutId);
    };
  }, [refreshAll, selectedDoc?.id, selectedDoc?.status, user]);

  const handleLogin = async (username, password) => {
    setStartupError('');
    const actor = await loginReviewer(username, password);
    setUser(actor);
    setActiveTab('intake');
    await refreshAll(actor);
  };

  const handleLogout = () => {
    clearAuthSession();
    setUser(null);
    setProcessingError('');
    setMetrics(null);
    setDocuments([]);
    setSelectedDoc(null);
    setActiveTab('intake');
  };

  const handleSelectDoc = async (docId) => {
    setProcessingError('');
    const detail = await api.getDocument(docId);
    setSelectedDoc(detail);
  };

  const handleUploaded = async (detail) => {
    setProcessingError('');
    setSelectedDoc(detail);
    await refreshAll(user, detail.id);
  };

  const handleDecisionSubmitted = async (updatedDoc) => {
    setSelectedDoc(updatedDoc);
    await refreshAll(user, updatedDoc.id);
  };

  const handleInspectFromQueue = async (docId) => {
    setProcessingError('');
    const detail = await api.getDocument(docId);
    setSelectedDoc(detail);
    setActiveTab('intake');
  };

  if (!ready) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F6F7F4] text-[#144535] text-sm font-medium">
        Initializing VeriDoc Forensics Workspace...
      </div>
    );
  }

  if (!user) {
    return <LoginScreen onLogin={handleLogin} error={startupError} />;
  }

  const canReview = user.role === 'SENIOR_REVIEWER' || user.role === 'COMPLIANCE_OFFICER';

  return (
    <div className="min-h-screen flex bg-[#F6F7F4]">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        pendingCount={metrics?.pending_review_count ?? 0}
        user={user}
        onLogout={handleLogout}
      />
      <main className="flex-1 min-w-0 px-6 py-6 max-w-[1440px]">
        {canReview && (
          <TopKpiStrip
            metrics={metrics}
            prototypeMode={Boolean(health?.models?.prototype_mode)}
            classificationPreviewAvailable={Boolean(health?.models?.classification_ready)}
            forgeryPreviewAvailable={Boolean(health?.models?.forgery_ready)}
          />
        )}
        {health && (!health.models?.classification_ready || !health.models?.forgery_ready) && (
          <div className="mb-5 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-[13px] text-amber-950">
            Document analysis requires both trained model checkpoints.
            {!health.models.classification_ready && ' ViT classifier is missing.'}
            {!health.models.forgery_ready && ' Forgery detector is missing.'}
          </div>
        )}
        {health?.models?.prototype_mode && (
          <div className="mb-5 rounded-xl border border-sky-200 bg-sky-50 px-4 py-2.5 text-[12.5px] text-sky-950">
            Prototype mode: SigLIP2 offers generic zero-shot class suggestions; legacy ViT/forgery checkpoints use synthetic-only training. None is validated on real Indian documents or makes automated decisions. Verify every document manually.
          </div>
        )}
        {activeTab === 'intake' && (
          <IntakeWorkbench
            documents={documents}
            selectedDoc={selectedDoc}
            onSelectDoc={handleSelectDoc}
            onUploaded={handleUploaded}
            onDecisionSubmitted={handleDecisionSubmitted}
            canReview={canReview}
            prototypeMode={Boolean(health?.models?.prototype_mode)}
            processingError={processingError}
          />
        )}
        {activeTab === 'queue' && (
          <ReviewQueue
            onInspectDocument={handleInspectFromQueue}
            prototypeMode={Boolean(health?.models?.prototype_mode)}
          />
        )}
        {activeTab === 'audit' && <AuditLogView prototypeMode={Boolean(health?.models?.prototype_mode)} />}
        {activeTab === 'benchmarks' && (
          <EvaluationBenchmarks prototypeMode={Boolean(health?.models?.prototype_mode)} />
        )}
      </main>
    </div>
  );
}

function LoginScreen({ onLogin, error }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [loginError, setLoginError] = useState('');

  const submit = async (event) => {
    event.preventDefault();
    setSubmitting(true);
    setLoginError('');
    try {
      await onLogin(username.trim(), password);
    } catch (err) {
      setLoginError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-[#F6F7F4] px-4">
      <form onSubmit={submit} className="w-full max-w-sm rounded-2xl border border-[#E4E7E1] bg-white p-6 shadow-sm">
        <h1 className="text-xl font-semibold text-[#111815]">VeriDoc Forensics</h1>
        <p className="mt-1 text-sm text-[#66736D]">Sign in with your assigned account.</p>
        <label className="mt-5 block text-xs font-semibold text-[#3B4742]">
          Username
          <input
            required
            autoComplete="username"
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            className="mt-1 w-full rounded-lg border border-[#D5DCD4] px-3 py-2 text-sm"
          />
        </label>
        <label className="mt-3 block text-xs font-semibold text-[#3B4742]">
          Password
          <input
            required
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            className="mt-1 w-full rounded-lg border border-[#D5DCD4] px-3 py-2 text-sm"
          />
        </label>
        {(loginError || error) && (
          <p role="alert" className="mt-3 text-sm text-rose-700">{loginError || error}</p>
        )}
        <button
          type="submit"
          disabled={submitting}
          className="mt-5 w-full rounded-lg bg-[#144535] px-4 py-2.5 text-sm font-semibold text-white disabled:opacity-50"
        >
          {submitting ? 'Signing in…' : 'Sign in'}
        </button>
      </form>
    </div>
  );
}
