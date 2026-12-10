import React, { useEffect, useState } from 'react';
import { AlertTriangle, ArrowRight, CheckCircle2, ShieldAlert } from 'lucide-react';
import { api } from '../api/client';

export default function ReviewQueue({ onInspectDocument, prototypeMode = false }) {
  const [items, setItems] = useState([]);
  const [includeResolved, setIncludeResolved] = useState(false);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const data = await api.getReviewQueue(includeResolved);
      setItems(data);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [includeResolved]);

  return (
    <div className="bg-white border border-[#E4E7E1] rounded-2xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h2 className="text-[17px] font-semibold text-[#111815]">Human-in-the-Loop Review Queue</h2>
          <p className="text-[12.5px] text-[#616E68]">
            {prototypeMode
              ? 'All documents require human verification. Prototype model labels and scores are not validated findings.'
              : 'Documents flagged as suspected forgery (s ≥ 0.78) or routed for manual verification (0.28 < s < 0.78 / low confidence).'}
          </p>
        </div>
        <label className="inline-flex items-center gap-2 text-[12.5px] text-[#3B4742] cursor-pointer">
          <input
            type="checkbox"
            checked={includeResolved}
            onChange={(e) => setIncludeResolved(e.target.checked)}
            className="rounded border-[#CBD2CA] text-[#144535] focus:ring-[#144535]"
          />
          Include resolved cases
        </label>
      </div>

      {loading ? (
        <div className="py-12 text-center text-[13px] text-[#66736D]">Loading review queue...</div>
      ) : items.length === 0 ? (
        <div className="py-12 text-center">
          <CheckCircle2 className="w-8 h-8 text-emerald-600 mx-auto mb-2" />
          <div className="text-[14px] font-semibold text-[#111815]">Queue is clear</div>
          <div className="text-[12.5px] text-[#66736D]">No documents pending human review.</div>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[13px]">
            <thead>
              <tr className="border-b border-[#E6EAE4] text-[11px] uppercase tracking-wider text-[#66736D]">
                <th className="py-2.5 pr-4">Document</th>
                <th className="py-2.5 pr-4">{prototypeMode ? 'Automated Type' : 'Category (ViT)'}</th>
                {!prototypeMode && <th className="py-2.5 pr-4">Fused Score (s)</th>}
                <th className="py-2.5 pr-4">Routing</th>
                <th className="py-2.5 pr-4">Review Status</th>
                <th className="py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F3EF]">
              {items.map((d) => (
                <tr key={d.id} className="hover:bg-[#FAFBF9]">
                  <td className="py-3 pr-4">
                    <div className="font-semibold text-[#111815]">{d.filename}</div>
                    <div className="text-[11px] font-mono text-[#6D7A74]">{d.id}</div>
                  </td>
                  <td className="py-3 pr-4">
                    {prototypeMode
                      ? <span className="text-[#6D7A74]">Not determined</span>
                      : <>
                          <span className="font-medium text-[#2F3A35]">{d.predicted_class}</span>
                          <span className="text-[11px] font-mono text-[#6D7A74] ml-1.5">
                            ({((d.classification_confidence ?? 0) * 100).toFixed(0)}%)
                          </span>
                        </>}
                  </td>
                  {!prototypeMode && <td className="py-3 pr-4 font-mono font-semibold tabular-nums">
                    <span className={(d.fused_score_s ?? 0) >= 0.78 ? 'text-rose-700' : 'text-amber-700'}>
                      {(d.fused_score_s ?? 0).toFixed(3)}
                    </span>
                  </td>}
                  <td className="py-3 pr-4">
                    {!prototypeMode && d.routing_decision === 'FLAGGED_FORGERY' ? (
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-rose-50 text-rose-800 border border-rose-200">
                        <ShieldAlert className="w-3 h-3" /> FLAGGED_FORGERY
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-50 text-amber-800 border border-amber-200">
                        <AlertTriangle className="w-3 h-3" /> {prototypeMode ? 'REVIEW REQUIRED' : 'MANUAL_REVIEW'}
                      </span>
                    )}
                  </td>
                  <td className="py-3 pr-4">
                    <span className="px-2 py-0.5 rounded-md text-[11.5px] font-medium bg-[#F2F4F0] text-[#3B4742]">
                      {d.review_status}
                    </span>
                  </td>
                  <td className="py-3 text-right">
                    <button
                      onClick={() => onInspectDocument(d.id)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#144535] hover:bg-[#0E3327] text-white text-[12px] font-medium transition"
                    >
                      Inspect & Decide <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
