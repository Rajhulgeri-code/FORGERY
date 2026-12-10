import React, { useEffect, useState } from 'react';
import { Download, Lock } from 'lucide-react';
import { api } from '../api/client';

export default function AuditLogView({ prototypeMode = false }) {
  const [logs, setLogs] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .getAuditLogs()
      .then(setLogs)
      .finally(() => setLoading(false));
  }, []);

  const exportCsv = () => {
    const header = ['id', 'timestamp', 'document_id', 'reviewer', 'decision', 'previous_status', 'new_status', 'model_version', 'remarks'];
    const rows = logs.map((r) =>
      header.map((k) => `"${String(r[k] ?? '').replaceAll('"', '""')}"`).join(',')
    );
    const blob = new Blob([[header.join(','), ...rows].join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'veridoc_compliance_audit_trail.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="bg-white border border-[#E4E7E1] rounded-2xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-[17px] font-semibold text-[#111815]">Append-Only Compliance Audit Trail</h2>
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#EEF5F1] text-[#144535] text-[11px] font-semibold">
              <Lock className="w-3 h-3" /> Immutable Ledger
            </span>
          </div>
          <p className="text-[12.5px] text-[#616E68] mt-0.5">
            {prototypeMode
              ? 'Historical automated outputs are preserved for audit but are not validated findings. Human reviewer decisions remain authoritative.'
              : 'Records every automated routing verdict and human reviewer decision with timestamp, remarks, and model version.'}
          </p>
        </div>
        <button
          onClick={exportCsv}
          disabled={logs.length === 0}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-[#D8DED6] bg-[#FAFBF9] hover:bg-[#EFF3EE] text-[12.5px] font-semibold text-[#111815] transition disabled:opacity-50"
        >
          <Download className="w-4 h-4" />
          Export CSV
        </button>
      </div>

      {loading ? (
        <div className="py-10 text-center text-[13px] text-[#66736D]">Loading audit logs...</div>
      ) : logs.length === 0 ? (
        <div className="py-10 text-center text-[13px] text-[#66736D]">
          No audit events recorded yet. Process or review a document to generate audit entries.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12.5px]">
            <thead>
              <tr className="border-b border-[#E6EAE4] text-[11px] uppercase tracking-wider text-[#66736D]">
                <th className="py-2.5 pr-3">ID</th>
                <th className="py-2.5 pr-3">Timestamp (UTC)</th>
                <th className="py-2.5 pr-3">Document ID</th>
                <th className="py-2.5 pr-3">Reviewer / Actor</th>
                <th className="py-2.5 pr-3">Decision</th>
                <th className="py-2.5 pr-3">Transition</th>
                <th className="py-2.5 pr-3">Model</th>
                <th className="py-2.5">Remarks</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F3EF]">
              {logs.map((log) => {
                const automatedPrototypeOutput = prototypeMode
                  && log.reviewer.startsWith('AI Pipeline')
                  && !['APPROVED', 'REJECTED'].includes(log.decision);
                return (
                <tr key={log.id} className="hover:bg-[#FAFBF9]">
                  <td className="py-2.5 pr-3 font-mono text-[#6D7A74]">#{log.id}</td>
                  <td className="py-2.5 pr-3 font-mono text-[11.5px] text-[#425049]">
                    {new Date(log.timestamp).toISOString().replace('T', ' ').slice(0, 19)}
                  </td>
                  <td className="py-2.5 pr-3 font-mono font-medium text-[#111815]">{log.document_id}</td>
                  <td className="py-2.5 pr-3 text-[#2F3A35]">{log.reviewer}</td>
                  <td className="py-2.5 pr-3">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                        automatedPrototypeOutput
                          ? 'bg-amber-50 text-amber-800'
                          : log.decision === 'APPROVED' || log.decision === 'CLEARED'
                          ? 'bg-emerald-50 text-emerald-800'
                          : log.decision === 'REJECTED' || log.decision === 'FLAGGED_FORGERY'
                          ? 'bg-rose-50 text-rose-800'
                          : 'bg-amber-50 text-amber-800'
                      }`}
                    >
                      {automatedPrototypeOutput ? 'UNVALIDATED MODEL OUTPUT' : log.decision}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-[11px] text-[#5B6761]">
                    {log.previous_status} → {log.new_status}
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-[11px] text-[#144535]">{log.model_version}</td>
                  <td className="py-2.5 text-[#425049] max-w-md">{log.remarks}</td>
                </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
