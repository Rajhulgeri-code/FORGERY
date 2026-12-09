import React, { useCallback, useEffect, useState } from 'react';
import { api, ensureDemoAuth, loginReviewer } from './api/client';
import AuditLogView from './components/AuditLogView';
import EvaluationBenchmarks from './components/EvaluationBenchmarks';
import IntakeWorkbench from './components/IntakeWorkbench';
import ReviewQueue from './components/ReviewQueue';
import Sidebar from './components/Sidebar';
import TopKpiStrip from './components/TopKpiStrip';

export default function App() {
  const [ready, setReady] = useState(false);
  const [user, setUser] = useState(null);
  const [activeTab, setActiveTab] = useState('intake');
  const [metrics, setMetrics] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [samples, setSamples] = useState([]);
  const [selectedDoc, setSelectedDoc] = useState(null);

  const refreshAll = useCallback(async (keepDocId = null) => {
    const [m, docs, samp] = await Promise.all([
      api.getMetrics(),
      api.listDocuments({ limit: 50 }),
      api.listSamples(),
    ]);
    setMetrics(m);
    setDocuments(docs);
    setSamples(samp.samples || []);
    const targetId = keepDocId || (docs[0]?.id ?? null);
    if (targetId) {
      const detail = await api.getDocument(targetId);
      setSelectedDoc(detail);
    }
  }, []);

  useEffect(() => {
    ensureDemoAuth()
      .then((actor) => {
        setUser(actor);
        return refreshAll();
      })
      .finally(() => setReady(true));
  }, [refreshAll]);

  const handleSelectDoc = async (docId) => {
    const detail = await api.getDocument(docId);
    setSelectedDoc(detail);
  };

  const handleUploaded = async (detail) => {
    setSelectedDoc(detail);
    await refreshAll(detail.id);
  };

  const handleDecisionSubmitted = async (updatedDoc) => {
    setSelectedDoc(updatedDoc);
    await refreshAll(updatedDoc.id);
  };

  const handleInspectFromQueue = async (docId) => {
    const detail = await api.getDocument(docId);
    setSelectedDoc(detail);
    setActiveTab('intake');
  };

  const handleSwitchUser = async () => {
    const isSenior = user?.role === 'SENIOR_REVIEWER';
    const nextUser = isSenior
      ? await loginReviewer('compliance.officer@veridoc.bank', 'officer123')
      : await loginReviewer('senior.reviewer@veridoc.bank', 'reviewer123');
    setUser(nextUser);
  };

  if (!ready) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F6F7F4] text-[#144535] text-sm font-medium">
        Initializing VeriDoc Forensics Workspace...
      </div>
    );
  }

  return (
    <div className="min-h-screen flex bg-[#F6F7F4]">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        pendingCount={metrics?.pending_review_count ?? 0}
        user={user}
        onSwitchUser={handleSwitchUser}
      />
      <main className="flex-1 min-w-0 px-6 py-6 max-w-[1440px]">
        <TopKpiStrip metrics={metrics} />

        {activeTab === 'intake' && (
          <IntakeWorkbench
            documents={documents}
            samples={samples}
            selectedDoc={selectedDoc}
            onSelectDoc={handleSelectDoc}
            onUploaded={handleUploaded}
            onDecisionSubmitted={handleDecisionSubmitted}
          />
        )}
        {activeTab === 'queue' && <ReviewQueue onInspectDocument={handleInspectFromQueue} />}
        {activeTab === 'audit' && <AuditLogView />}
        {activeTab === 'benchmarks' && <EvaluationBenchmarks />}
      </main>
    </div>
  );
}
