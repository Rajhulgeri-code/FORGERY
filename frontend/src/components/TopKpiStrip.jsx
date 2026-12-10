import React from 'react';
import { CheckCircle2, Clock, FileCheck2, ShieldAlert } from 'lucide-react';

export default function TopKpiStrip({
  metrics,
  prototypeMode = false,
  classificationPreviewAvailable = false,
  forgeryPreviewAvailable = false,
}) {
  const total = metrics?.total_documents ?? 0;
  const cleared = metrics?.cleared_count ?? 0;
  const review = metrics?.manual_review_count ?? 0;
  const flagged = metrics?.flagged_forgery_count ?? 0;
  const avgSec = metrics?.avg_processing_time_ms ? (metrics.avg_processing_time_ms / 1000).toFixed(2) : '0.00';

  const cards = prototypeMode ? [
    {
      label: 'Documents Processed',
      value: total,
      sub: `Avg latency ${avgSec}s / doc`,
      icon: FileCheck2,
      tone: 'text-[#144535] bg-[#EEF5F1]',
    },
    {
      label: 'Pending Human Review',
      value: metrics?.pending_review_count ?? review,
      sub: 'Every document needs reviewer verification',
      icon: Clock,
      tone: 'text-amber-700 bg-amber-50',
    },
    {
      label: 'Classification Preview',
      value: classificationPreviewAvailable ? 'Enabled' : 'Unavailable',
      sub: classificationPreviewAvailable ? 'Experimental suggestion · manual review' : 'No classifier checkpoint',
      icon: CheckCircle2,
      tone: classificationPreviewAvailable ? 'text-amber-700 bg-amber-50' : 'text-slate-700 bg-slate-100',
    },
    {
      label: 'Forgery Preview',
      value: forgeryPreviewAvailable ? 'Enabled' : 'Unavailable',
      sub: forgeryPreviewAvailable ? 'Experimental score · manual review' : 'No forgery checkpoint',
      icon: ShieldAlert,
      tone: forgeryPreviewAvailable ? 'text-amber-700 bg-amber-50' : 'text-slate-700 bg-slate-100',
    },
  ] : [
    {
      label: 'Documents Processed',
      value: total,
      sub: `Avg latency ${avgSec}s / doc`,
      icon: FileCheck2,
      tone: 'text-[#144535] bg-[#EEF5F1]',
    },
    {
      label: 'Auto-Cleared (s ≤ 0.28)',
      value: cleared,
      sub: 'High confidence + valid fields',
      icon: CheckCircle2,
      tone: 'text-emerald-700 bg-emerald-50',
    },
    {
      label: 'Sent to Manual Review',
      value: review,
      sub: `${metrics?.pending_review_count ?? 0} pending human decision`,
      icon: Clock,
      tone: 'text-amber-700 bg-amber-50',
    },
    {
      label: 'Flagged Suspected Forgery',
      value: flagged,
      sub: 'Score s ≥ 0.78 (τ_h triggered)',
      icon: ShieldAlert,
      tone: 'text-rose-700 bg-rose-50',
    },
  ];

  return (
    <div className="mb-6">
      <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
        <div>
          <h1 className="text-[30px] leading-tight tracking-tight text-[#111815] font-serif">
            Documents, <span className="italic text-[#144535]">in focus.</span>
          </h1>
          <p className="text-[13.5px] text-[#5B6761] mt-1">
            {prototypeMode
              ? 'OCR plus experimental classification and forgery previews; automated decisions remain disabled until real-document validation.'
              : 'End-to-end ViT classification, EasyOCR/NLP field validation, and 4-branch hybrid forgery localization.'}
          </p>
        </div>
        <div className="flex items-center gap-2 text-[12px] text-[#52605A] bg-white border border-[#E4E7E1] px-3 py-1.5 rounded-full">
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
          <span>Store: <strong className="font-mono text-[#111815]">{metrics?.db_backend || 'sqlite'}</strong></span>
          <span className="text-[#CBD2CA]">|</span>
          <span>Model: <strong className="font-mono text-[#111815]">{metrics?.model_version || 'vit-hybrid-v1.0.0'}</strong></span>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        {cards.map((c) => {
          const Icon = c.icon;
          return (
            <div
              key={c.label}
              className="bg-white border border-[#E4E7E1] rounded-2xl p-4 shadow-[0_1px_2px_rgba(17,24,21,0.03)] flex items-start justify-between"
            >
              <div>
                <div className="text-[12px] font-medium text-[#616E68]">{c.label}</div>
                <div className="text-[26px] font-semibold text-[#111815] tabular-nums mt-1 leading-none">
                  {c.value}
                </div>
                <div className="text-[11.5px] text-[#738079] mt-2">{c.sub}</div>
              </div>
              <div className={`w-9 h-9 rounded-xl flex items-center justify-center ${c.tone}`}>
                <Icon className="w-4 h-4" />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
