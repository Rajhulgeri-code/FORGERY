import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  FileWarning,
  Layers,
  ShieldAlert,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
  XCircle,
} from 'lucide-react';
import { api, artifactUrl } from '../api/client';

const LAYER_TABS = [
  { key: 'overlay', label: 'Localized Overlay' },
  { key: 'original', label: 'Original Upload' },
  { key: 'ela', label: 'ELA Heatmap (Q=90)' },
  { key: 'heatmap', label: 'Grad-CAM Heatmap' },
  { key: 'edge', label: 'Sobel Edge' },
  { key: 'freq', label: 'Block-DCT Freq' },
  { key: 'enhanced', label: 'Preprocessed (OCR)' },
];

function routingBadge(decision, prototypeMode, reviewStatus) {
  if (prototypeMode) {
    if (reviewStatus === 'APPROVED') {
      return {
        cls: 'bg-emerald-50 text-emerald-800 border-emerald-200',
        icon: ShieldCheck,
        title: 'APPROVED BY REVIEWER',
      };
    }
    if (reviewStatus === 'REJECTED') {
      return {
        cls: 'bg-rose-50 text-rose-800 border-rose-200',
        icon: ShieldAlert,
        title: 'REJECTED BY REVIEWER',
      };
    }
    return {
      cls: 'bg-amber-50 text-amber-800 border-amber-200',
      icon: AlertTriangle,
      title: 'REVIEW REQUIRED',
    };
  }
  if (decision === 'CLEARED') {
    return {
      cls: 'bg-emerald-50 text-emerald-800 border-emerald-200',
      icon: ShieldCheck,
      title: 'CLEARED',
    };
  }
  if (decision === 'FLAGGED_FORGERY') {
    return {
      cls: 'bg-rose-50 text-rose-800 border-rose-200',
      icon: ShieldAlert,
      title: 'FLAGGED AS SUSPECTED FORGERY',
    };
  }
  return {
    cls: 'bg-amber-50 text-amber-800 border-amber-200',
    icon: AlertTriangle,
    title: 'ROUTED TO MANUAL REVIEW',
  };
}

export default function DocumentInspector({ doc, onDecisionSubmitted, canReview, prototypeMode = false }) {
  const [activeLayer, setActiveLayer] = useState('overlay');
  const [remarks, setRemarks] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [errMsg, setErrMsg] = useState('');

  if (!doc) {
    return (
      <div className="bg-white border border-[#E4E7E1] rounded-2xl p-10 text-center h-full flex flex-col items-center justify-center min-h-[540px]">
        <div className="w-14 h-14 rounded-2xl bg-[#EEF5F1] text-[#144535] flex items-center justify-center mb-4">
          <Eye className="w-6 h-6" />
        </div>
        <h3 className="text-[18px] font-semibold text-[#111815]">From upload to insight</h3>
        <p className="text-[13.5px] text-[#616E68] max-w-md mt-2 leading-relaxed">
          Upload any banking document (PAN, Aadhaar, Cheque, Bank Statement, Salary Slip, Loan Application, or KYC Form)
          or click a sample on the left to inspect ViT classification, OCR field validation, and Grad-CAM + ELA localization.
        </p>
      </div>
    );
  }

  const prototypeScore = doc.forgery_verdict === 'PROTOTYPE_SCORE';
  const unvalidatedModels = prototypeMode || prototypeScore || doc.forgery_verdict === 'UNAVAILABLE' || !doc.predicted_class;
  const experimentalClassPreview = unvalidatedModels && Boolean(doc.predicted_class);
  const experimentalForgeryPreview = unvalidatedModels && prototypeScore && doc.fused_score_s != null;
  const hasExperimentalPreview = experimentalClassPreview || experimentalForgeryPreview;
  const badge = routingBadge(doc.routing_decision, unvalidatedModels, doc.review_status);
  const BadgeIcon = badge.icon;
  const fused = doc.fused_score_s ?? 0;
  const topProbs = Object.entries(doc.class_probabilities || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4);
  const typeCue = doc.consistency_notes
    ?.find((note) => note.startsWith('OCR document-type cue: '))
    ?.match(/^OCR document-type cue: ([^(]+?)(?:\s*\(|$)/)?.[1]
    ?.trim();

  const signalBars = [
    { label: '4-Branch CNN Score (p_c)', val: doc.cnn_score_pc ?? 0, desc: 'RGB + ELA + Sobel + DCT neural fusion' },
    { label: 'ELA Discontinuity (e)', val: doc.ela_stat_e ?? 0, desc: 'JPEG Q=90 recompression error contrast' },
    { label: 'Metadata Risk (m)', val: doc.metadata_risk_m ?? 0, desc: 'EXIF / XMP / PDF producer & timestamp checks' },
    { label: 'Field Penalty (v)', val: doc.field_penalty_v ?? 0, desc: 'Regex / Verhoeff / arithmetic validation penalty' },
  ];

  const handleDecision = async (decision) => {
    setSubmitting(true);
    setErrMsg('');
    try {
      const updated = await api.submitDecision(doc.id, decision, remarks);
      setRemarks('');
      onDecisionSubmitted?.(updated);
    } catch (e) {
      setErrMsg(e.message);
    } finally {
      setSubmitting(false);
    }
  };

  const visibleLayers = unvalidatedModels
    ? LAYER_TABS.filter((tab) =>
        ['original', 'enhanced', 'ela', 'edge', 'freq'].includes(tab.key)
        || (experimentalForgeryPreview && ['overlay', 'heatmap'].includes(tab.key)))
    : LAYER_TABS;
  const availableLayer = doc.artifacts?.[activeLayer] && visibleLayers.some((tab) => tab.key === activeLayer)
    ? activeLayer
    : unvalidatedModels && doc.artifacts?.ela
    ? 'ela'
    : 'original';

  return (
    <div className="space-y-4">
      {/* Header Verdict Banner */}
      <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4 shadow-[0_1px_2px_rgba(17,24,21,0.03)]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11.5px] font-semibold border ${badge.cls}`}>
                <BadgeIcon className="w-3.5 h-3.5" />
                {badge.title}
              </span>
              <span className="text-[12px] font-mono text-[#616E68]">{doc.id}</span>
              <span className="text-[12px] px-2 py-0.5 rounded-md bg-[#F2F4F0] text-[#3B4742] font-medium">
                Review: {doc.review_status}
              </span>
            </div>
            <h2 className="text-[17px] font-semibold text-[#111815] mt-2">{doc.filename}</h2>
            <p className="text-[12.5px] text-[#5B6761] mt-0.5">
              {unvalidatedModels
                ? hasExperimentalPreview
                  ? 'Experimental model previews are enabled, but are not validated for real documents. Human review is required.'
                  : 'Prototype outputs are not evidence of forgery or a verified document type. Human review is required.'
                : doc.routing_reason}
            </p>
          </div>
          <div className="text-right">
            <div className="text-[11px] uppercase tracking-wider text-[#6D7A74] font-semibold">
              {unvalidatedModels
                ? experimentalClassPreview
                  ? 'Experimental Class Suggestion · Not Validated'
                  : typeCue ? 'OCR Text Cue · Unverified' : 'Document Type · Not Determined'
                : 'Predicted Category'}
            </div>
            <div className="text-[20px] font-semibold text-[#144535] mt-0.5">
              {unvalidatedModels
                ? (experimentalClassPreview ? doc.predicted_class : typeCue || '—')
                : (doc.predicted_class || '—')}
            </div>
            {unvalidatedModels ? (
              <div className="text-[12px] text-[#5B6761]">
                {experimentalClassPreview
                  ? `Prototype confidence: ${((doc.classification_confidence ?? 0) * 100).toFixed(1)}% · not validated`
                  : typeCue
                    ? 'Text match only; confirm the document type manually.'
                    : 'No reliable OCR type cue; no model preview is available.'}
              </div>
            ) : (
              <div className="text-[12px] text-[#5B6761] font-mono tabular-nums">
                Conf: {((doc.classification_confidence ?? 0) * 100).toFixed(1)}% · {doc.processing_time_ms ?? 0} ms
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Visual Forensics & Risk Score Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left: Visual Localization Viewer (7 cols) */}
        <div className="xl:col-span-7 bg-white border border-[#E4E7E1] rounded-2xl p-4 flex flex-col">
          <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
            <div className="flex items-center gap-2 text-[13px] font-semibold text-[#111815]">
              <Layers className="w-4 h-4 text-[#144535]" />
              {unvalidatedModels ? 'Forensic Maps · Exploratory Only' : 'Forensic Layer Inspector'}
            </div>
            <div className="flex flex-wrap gap-1">
              {visibleLayers.map((tab) => {
                const enabled = Boolean(doc.artifacts?.[tab.key]);
                return (
                  <button
                    key={tab.key}
                    disabled={!enabled}
                    onClick={() => setActiveLayer(tab.key)}
                    className={`px-2.5 py-1 rounded-lg text-[11.5px] font-medium transition ${
                      availableLayer === tab.key
                        ? 'bg-[#144535] text-white'
                        : enabled
                        ? 'bg-[#F3F5F2] text-[#425049] hover:bg-[#E7ECE6]'
                        : 'bg-[#F8F9F7] text-[#B4BDB7] cursor-not-allowed'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="bg-[#0F1412] rounded-xl overflow-hidden border border-[#E4E7E1] flex items-center justify-center min-h-[290px] max-h-[380px]">
            {doc.artifacts?.[availableLayer] ? (
              <img
                src={artifactUrl(doc.id, availableLayer)}
                alt={availableLayer}
                className="max-h-[370px] w-auto object-contain"
              />
            ) : (
              <span className="text-xs text-slate-400">Preview unavailable</span>
            )}
          </div>

          {/* Prototype heatmaps are not reliable evidence of tampering. */}
          {!unvalidatedModels && <div className="mt-3">
            <div className="text-[12px] font-semibold text-[#3B4742] mb-1.5">
              Localized Suspicious Regions ({doc.localization_boxes?.length || 0})
            </div>
            {doc.localization_boxes && doc.localization_boxes.length > 0 ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {doc.localization_boxes.map((b, idx) => (
                  <div
                    key={idx}
                    className="px-3 py-2 rounded-xl bg-rose-50/70 border border-rose-200/80 text-[12px] flex items-center justify-between"
                  >
                    <div>
                      <div className="font-semibold text-rose-900">Region #{idx + 1} ({b.w}×{b.h}px)</div>
                      <div className="text-[11px] text-rose-700">{b.reason}</div>
                    </div>
                    <span className="font-mono font-semibold text-rose-800 bg-white px-2 py-0.5 rounded-md border border-rose-200">
                      {Math.round(b.confidence * 100)}%
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-[12px] text-[#66736D] bg-[#F7F8F5] px-3 py-2 rounded-xl border border-[#EAEDE8]">
                No localized tampering bounding boxes crossed the anomaly threshold.
              </div>
            )}
          </div>}
        </div>

        {/* Right: Hybrid Score Fusion + ViT Probabilities + Metadata (5 cols) */}
        <div className="xl:col-span-5 space-y-4">
          {unvalidatedModels ? (
            <div className="space-y-4">
              <div className="rounded-2xl border border-amber-300 bg-amber-50 p-4 text-[13px] text-amber-950">
                <div className="font-semibold">
                  {hasExperimentalPreview ? 'Experimental model preview · not a verdict' : 'Model preview unavailable'}
                </div>
                <p className="mt-1 leading-relaxed">
                  Current checkpoints were trained on synthetic-only data and are not validated on real documents.
                  These outputs are for testing only; they cannot confirm authenticity or manipulation, and every
                  document still requires human review.
                  ELA, edge, frequency, and Grad-CAM maps are visual diagnostics, not proof.
                </p>
              </div>
              {experimentalForgeryPreview && (
                <div className="rounded-2xl border border-[#E4E7E1] bg-white p-4">
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-[13px] font-semibold text-[#111815]">Prototype forgery-model score</span>
                    <span className="text-[18px] font-mono font-bold text-amber-800 tabular-nums">
                      {(fused * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="mt-1 text-[11.5px] leading-relaxed text-[#5B6761]">
                    Synthetic-data prototype score only; not calibrated as a real-document probability.
                  </p>
                </div>
              )}
              {experimentalClassPreview && (
                <div className="rounded-2xl border border-[#E4E7E1] bg-white p-4">
                  <div className="text-[13px] font-semibold text-[#111815] mb-2.5">
                    ViT-B/16 Prototype Class Distribution
                  </div>
                  <div className="space-y-2">
                    {topProbs.map(([cls, p]) => (
                      <div key={cls} className="flex items-center gap-2 text-[12px]">
                        <span className="w-32 truncate text-[#425049]">{cls}</span>
                        <div className="flex-1 h-2 rounded-full bg-[#F0F2EE] overflow-hidden">
                          <div className="h-full bg-amber-600 rounded-full" style={{ width: `${(p * 100).toFixed(1)}%` }} />
                        </div>
                        <span className="w-12 text-right font-mono text-[11px] text-[#111815] tabular-nums">
                          {(p * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
          <>
          {/* Hybrid Score Card */}
          <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-[13px] font-semibold text-[#111815]">Hybrid Forgery Risk Score (s)</span>
              <span
                className={`text-[18px] font-mono font-bold tabular-nums ${
                  fused >= 0.78 ? 'text-rose-700' : fused <= 0.28 ? 'text-emerald-700' : 'text-amber-700'
                }`}
              >
                {fused.toFixed(3)}
              </span>
            </div>

            {/* Threshold Gauge */}
            <div className="relative h-3 rounded-full bg-gradient-to-r from-emerald-200 via-amber-200 to-rose-300 overflow-visible mb-1.5">
              <div
                className="absolute top-[-3px] bottom-[-3px] w-0.5 bg-[#144535]"
                style={{ left: '28%' }}
                title="tau_l = 0.28"
              />
              <div
                className="absolute top-[-3px] bottom-[-3px] w-0.5 bg-rose-800"
                style={{ left: '78%' }}
                title="tau_h = 0.78"
              />
              <div
                className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-4 h-4 rounded-full bg-[#111815] border-2 border-white shadow"
                style={{ left: `${Math.min(98, Math.max(2, fused * 100))}%` }}
              />
            </div>
            <div className="flex justify-between text-[10.5px] font-mono text-[#6D7A74] mb-4">
              <span>0.00 Cleared</span>
              <span>τ_l=0.28</span>
              <span>τ_h=0.78</span>
              <span>1.00 Forged</span>
            </div>

            <div className="space-y-2.5">
              {signalBars.map((sig) => (
                <div key={sig.label}>
                  <div className="flex justify-between text-[11.5px] mb-1">
                    <span className="font-medium text-[#2F3A35]">{sig.label}</span>
                    <span className="font-mono font-semibold text-[#111815] tabular-nums">
                      {(sig.val * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-[#EFF2ED] overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        sig.val >= 0.7 ? 'bg-rose-600' : sig.val >= 0.35 ? 'bg-amber-500' : 'bg-[#1B5E48]'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(2, sig.val * 100))}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* ViT Classification Probabilities */}
          <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
            <div className="text-[13px] font-semibold text-[#111815] mb-2.5">ViT-B/16 Top Class Distribution</div>
            <div className="space-y-2">
              {topProbs.map(([cls, p]) => (
                <div key={cls} className="flex items-center gap-2 text-[12px]">
                  <span className="w-32 truncate text-[#425049]">{cls}</span>
                  <div className="flex-1 h-2 rounded-full bg-[#F0F2EE] overflow-hidden">
                    <div className="h-full bg-[#144535] rounded-full" style={{ width: `${(p * 100).toFixed(1)}%` }} />
                  </div>
                  <span className="w-12 text-right font-mono text-[11px] text-[#111815] tabular-nums">
                    {(p * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
          </>
          )}

          {/* Metadata Forensics */}
          <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
            <div className="flex items-center gap-1.5 text-[13px] font-semibold text-[#111815] mb-2">
              <FileWarning className="w-4 h-4 text-[#144535]" />
              {unvalidatedModels ? 'Metadata Observations · Not Proof' : 'Metadata Forensics'}
            </div>
            {doc.metadata_flags && doc.metadata_flags.length > 0 ? (
              <ul className="space-y-1.5">
                {doc.metadata_flags.map((flag, i) => (
                  <li key={i} className="text-[12px] px-2.5 py-1.5 rounded-lg bg-amber-50/80 border border-amber-200 text-amber-950">
                    <span className="font-semibold uppercase text-[10px] mr-1.5">[{flag.severity}]</span>
                    {flag.detail}
                  </li>
                ))}
              </ul>
            ) : (
              <div className="text-[12px] text-[#5B6761] bg-[#F7F8F5] px-3 py-2 rounded-lg">
                No editing software signatures, timestamp mismatches, or incremental PDF save anomalies detected.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Extracted & Validated Fields + Reviewer Decision */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className={`${canReview ? 'xl:col-span-7' : 'xl:col-span-12'} bg-white border border-[#E4E7E1] rounded-2xl p-4`}>
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="text-[13.5px] font-semibold text-[#111815]">Extracted & Validated Fields</h3>
              <p className="text-[11.5px] text-[#66736D]">
                Engine: <span className="font-mono">{doc.ocr_engine || 'EasyOCR'}</span> · Mean OCR Confidence:{' '}
                <span className="font-mono">{((doc.ocr_confidence ?? 0) * 100).toFixed(1)}%</span>
              </p>
            </div>
            <span
              className={`px-2.5 py-1 rounded-full text-[11px] font-semibold ${
                doc.all_validations_passed
                  ? 'bg-emerald-50 text-emerald-800 border border-emerald-200'
                  : 'bg-rose-50 text-rose-800 border border-rose-200'
              }`}
            >
              {unvalidatedModels
                ? doc.all_validations_passed ? 'OCR Format Checks Passed' : 'OCR Format Issues'
                : doc.all_validations_passed ? 'All Validations Passed' : 'Validation Issues Detected'}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12.5px]">
              <thead>
                <tr className="border-b border-[#E9ECE7] text-[#616E68] text-[11px] uppercase tracking-wider">
                  <th className="py-2 pr-3 font-semibold">Field</th>
                  <th className="py-2 pr-3 font-semibold">Extracted Value</th>
                  <th className="py-2 pr-3 font-semibold">Status</th>
                  <th className="py-2 font-semibold">Validation Rule</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F3EF]">
                {(doc.fields || []).length === 0 && (
                  <tr>
                    <td colSpan={4} className="py-4 text-center text-[#66736D]">
                      No structured fields were extracted from this document.
                    </td>
                  </tr>
                )}
                {(doc.fields || []).map((f, idx) => (
                  <tr key={idx} className="hover:bg-[#FAFBF9]">
                    <td className="py-2.5 pr-3 font-medium text-[#2F3A35]">{f.field_name}</td>
                    <td className="py-2.5 pr-3 font-mono text-[#111815]">{f.value}</td>
                    <td className="py-2.5 pr-3">
                      {f.valid ? (
                        <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                          <CheckCircle2 className="w-3.5 h-3.5" /> {unvalidatedModels ? 'Format OK' : 'Valid'}
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-rose-700 font-medium">
                          <XCircle className="w-3.5 h-3.5" /> {unvalidatedModels ? 'Format issue' : 'Failed'}
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 text-[#5B6761] text-[11.5px]">{f.validation_message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {doc.consistency_notes?.length > 0 && (
            <div className="mt-3 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-amber-900">OCR consistency notes</div>
              <ul className="mt-1 space-y-1">
                {doc.consistency_notes.map((note, idx) => (
                  <li key={idx} className="text-[12px] text-amber-950">{note}</li>
                ))}
              </ul>
            </div>
          )}
          <details className="mt-3 rounded-xl border border-[#E4E7E1] bg-[#FAFBF9]">
            <summary className="cursor-pointer px-3 py-2.5 text-[12px] font-semibold text-[#2F3A35]">
              Raw OCR text
            </summary>
            <pre className="max-h-56 overflow-auto whitespace-pre-wrap border-t border-[#E4E7E1] px-3 py-2.5 text-[12px] leading-relaxed text-[#425049]">
              {doc.raw_text?.trim() || 'No readable text detected. Check the image quality or OCR engine availability.'}
            </pre>
          </details>
        </div>

        {canReview && (
        <div className="xl:col-span-5 bg-white border border-[#E4E7E1] rounded-2xl p-4 flex flex-col justify-between">
          <div>
            <h3 className="text-[13.5px] font-semibold text-[#111815]">Reviewer Decision & Audit Entry</h3>
            <p className="text-[11.5px] text-[#66736D] mt-0.5">
              Every decision is immutably appended to the compliance audit log with reviewer ID, timestamp, and model version.
            </p>

            <label className="block text-[12px] font-medium text-[#3B4742] mt-3 mb-1.5">
              Compliance Remarks
            </label>
            <textarea
              rows={3}
              value={remarks}
              onChange={(e) => setRemarks(e.target.value)}
              placeholder="Describe the document issue found during manual review."
              className="w-full rounded-xl border border-[#DCE0D8] bg-[#FAFBF9] px-3 py-2 text-[12.5px] focus:outline-none focus:ring-2 focus:ring-[#144535]/20 focus:border-[#144535]"
            />
            {errMsg && <div className="mt-2 text-[12px] text-rose-700">{errMsg}</div>}
          </div>

          <div className="mt-4 flex items-center gap-2.5">
            <button
              disabled={submitting}
              onClick={() => handleDecision('APPROVED')}
              className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-[#144535] hover:bg-[#0E3327] text-white text-[13px] font-semibold transition disabled:opacity-50"
            >
              <ThumbsUp className="w-4 h-4" />
              Approve Document
            </button>
            <button
              disabled={submitting}
              onClick={() => handleDecision('REJECTED')}
              className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-rose-700 hover:bg-rose-800 text-white text-[13px] font-semibold transition disabled:opacity-50"
            >
              <ThumbsDown className="w-4 h-4" />
              Reject Document
            </button>
          </div>
        </div>
        )}
      </div>
    </div>
  );
}
