import React, { useEffect, useState } from 'react';
import { Award, Cpu, Layers, ShieldCheck } from 'lucide-react';
import { api } from '../api/client';

export default function EvaluationBenchmarks({ prototypeMode = false }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (prototypeMode) {
      setLoading(false);
      return;
    }

    api
      .getEvaluationSummary()
      .then(setData)
      .finally(() => setLoading(false));
  }, [prototypeMode]);

  if (prototypeMode) {
    return (
      <div className="rounded-2xl border border-sky-200 bg-sky-50 p-6">
        <h3 className="text-[15px] font-semibold text-sky-950">No validated real-document benchmarks</h3>
        <p className="mt-1 text-[12.5px] text-sky-900">
          Existing evaluation results are from prototype data and are withheld. Real performance can only be reported
          after evaluation on authorized, labeled documents kept separate by source from training data.
        </p>
      </div>
    );
  }

  if (loading) {
    return <div className="bg-white border border-[#E4E7E1] rounded-2xl p-8 text-center text-[13px] text-[#66736D]">Loading evaluated model benchmarks...</div>;
  }

  const cls = data?.classification;
  const forg = data?.forgery;
  const sys = data?.system;

  if (!cls && !forg) {
    return (
      <div className="bg-white border border-[#E4E7E1] rounded-2xl p-8 text-center">
        <h3 className="text-[15px] font-semibold text-[#111815]">Evaluation metrics not generated yet</h3>
        <p className="text-[12.5px] text-[#66736D] mt-1">
          Run the training and evaluation suite to populate live Table III, Table IV, and Table V metrics.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Top Headline Benchmarks */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
          <div className="flex items-center justify-between text-[12px] text-[#616E68]">
            <span>ViT-B/16 Test Accuracy</span>
            <Award className="w-4 h-4 text-[#144535]" />
          </div>
          <div className="text-[26px] font-semibold text-[#144535] tabular-nums mt-1">
            {cls?.vit?.overall_accuracy ?? '—'}%
          </div>
          <div className="text-[11.5px] text-[#6D7A74] mt-1">
            vs ResNet-50 baseline: {cls?.resnet50?.overall_accuracy ?? '—'}%
          </div>
        </div>

        <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
          <div className="flex items-center justify-between text-[12px] text-[#616E68]">
            <span>Full Hybrid ROC-AUC</span>
            <ShieldCheck className="w-4 h-4 text-[#144535]" />
          </div>
          <div className="text-[26px] font-semibold text-[#111815] tabular-nums mt-1">
            {forg?.ablations?.find((a) => a.variant.includes('Full hybrid'))?.roc_auc ?? '—'}
          </div>
          <div className="text-[11.5px] text-[#6D7A74] mt-1">
            F1: {forg?.ablations?.find((a) => a.variant.includes('Full hybrid'))?.f1 ?? '—'} · IoU:{' '}
            {forg?.ablations?.find((a) => a.variant.includes('Full hybrid'))?.iou ?? '—'}
          </div>
        </div>

        <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
          <div className="flex items-center justify-between text-[12px] text-[#616E68]">
            <span>Field Extraction Accuracy</span>
            <Layers className="w-4 h-4 text-[#144535]" />
          </div>
          <div className="text-[26px] font-semibold text-[#111815] tabular-nums mt-1">
            {sys?.field_extraction_accuracy ?? '—'}%
          </div>
          <div className="text-[11.5px] text-[#6D7A74] mt-1">
            EasyOCR + Tesseract + spaCy/Regex
          </div>
        </div>

        <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
          <div className="flex items-center justify-between text-[12px] text-[#616E68]">
            <span>End-to-End Latency</span>
            <Cpu className="w-4 h-4 text-[#144535]" />
          </div>
          <div className="text-[26px] font-semibold text-[#111815] tabular-nums mt-1">
            {sys?.avg_processing_time_sec ?? '—'}s
          </div>
          <div className="text-[11.5px] text-[#6D7A74] mt-1">
            Manual review routing: {forg?.manual_review_rate ?? '—'}%
          </div>
        </div>
      </div>

      {/* Table III + Table IV */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {cls?.vit?.per_class && (
          <div className="bg-white border border-[#E4E7E1] rounded-2xl p-5">
            <h3 className="text-[14.5px] font-semibold text-[#111815] mb-1">
              Table III — ViT Classification Results on Test Split
            </h3>
            <p className="text-[12px] text-[#66736D] mb-3">
              Evaluated on {cls.vit.test_samples} held-out documents across 7 banking categories.
            </p>
            <table className="w-full text-left border-collapse text-[12.5px]">
              <thead>
                <tr className="border-b border-[#E6EAE4] text-[11px] uppercase text-[#66736D]">
                  <th className="py-2">Class</th>
                  <th className="py-2 text-right">Precision</th>
                  <th className="py-2 text-right">Recall</th>
                  <th className="py-2 text-right">F1-Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F3EF] tabular-nums">
                {cls.vit.per_class.map((row) => (
                  <tr key={row.class_name}>
                    <td className="py-2 font-medium text-[#111815]">{row.class_name}</td>
                    <td className="py-2 text-right font-mono">{row.precision.toFixed(1)}%</td>
                    <td className="py-2 text-right font-mono">{row.recall.toFixed(1)}%</td>
                    <td className="py-2 text-right font-mono font-semibold text-[#144535]">{row.f1.toFixed(1)}%</td>
                  </tr>
                ))}
                <tr className="border-t-2 border-[#DCE2DA] font-semibold bg-[#FAFBF9]">
                  <td className="py-2.5">Macro Overall</td>
                  <td className="py-2.5 text-right font-mono">{cls.vit.macro_precision.toFixed(1)}%</td>
                  <td className="py-2.5 text-right font-mono">{cls.vit.macro_recall.toFixed(1)}%</td>
                  <td className="py-2.5 text-right font-mono text-[#144535]">{cls.vit.macro_f1.toFixed(1)}%</td>
                </tr>
              </tbody>
            </table>
          </div>
        )}

        {forg?.ablations && (
          <div className="bg-white border border-[#E4E7E1] rounded-2xl p-5">
            <h3 className="text-[14.5px] font-semibold text-[#111815] mb-1">
              Table IV — Ablation of the Hybrid Forgery Detector
            </h3>
            <p className="text-[12px] text-[#66736D] mb-3">
              Incremental contribution of ELA, Metadata, RGB, Edge-Attention, DCT Frequency, and Logistic Fusion.
            </p>
            <table className="w-full text-left border-collapse text-[12.5px]">
              <thead>
                <tr className="border-b border-[#E6EAE4] text-[11px] uppercase text-[#66736D]">
                  <th className="py-2">Variant</th>
                  <th className="py-2 text-right">F1</th>
                  <th className="py-2 text-right">ROC-AUC</th>
                  <th className="py-2 text-right">Pixel IoU</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F3EF] tabular-nums">
                {forg.ablations.map((row) => (
                  <tr
                    key={row.variant}
                    className={row.variant.includes('Full hybrid') ? 'bg-[#EEF5F1]/70 font-semibold' : ''}
                  >
                    <td className="py-2 text-[#111815]">{row.variant}</td>
                    <td className="py-2 text-right font-mono">{row.f1.toFixed(2)}</td>
                    <td className="py-2 text-right font-mono text-[#144535]">{row.roc_auc.toFixed(2)}</td>
                    <td className="py-2 text-right font-mono">{row.iou != null ? row.iou.toFixed(2) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Table V Robustness + Learned Fusion Weights */}
      {forg?.robustness && (
        <div className="bg-white border border-[#E4E7E1] rounded-2xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
            <div>
              <h3 className="text-[14.5px] font-semibold text-[#111815]">
                Table V — Robustness Under Perturbations & Inpainting Edits (ROC-AUC)
              </h3>
              <p className="text-[12px] text-[#66736D]">
                Comparison between ELA-only baseline and Full Hybrid Detector on perturbed test splits.
              </p>
            </div>
            {forg.fusion_weights && (
              <div className="text-[11.5px] font-mono bg-[#F6F7F4] border border-[#E2E7E0] px-3 py-1.5 rounded-lg text-[#2F3A35]">
                Learned Eq.(4): w₁={forg.fusion_weights.w1}, w₂={forg.fusion_weights.w2}, w₃={forg.fusion_weights.w3}, w₄={forg.fusion_weights.w4}, b={forg.fusion_weights.b}
              </div>
            )}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {forg.robustness.map((r) => (
              <div key={r.condition} className="p-3.5 rounded-xl bg-[#FAFBF9] border border-[#E8ECE6]">
                <div className="text-[12px] font-semibold text-[#111815] mb-2">{r.condition}</div>
                <div className="flex justify-between text-[12px] text-[#616E68]">
                  <span>ELA only</span>
                  <span className="font-mono">{r.ela_only_auc.toFixed(2)}</span>
                </div>
                <div className="flex justify-between text-[12.5px] font-semibold text-[#144535] mt-1">
                  <span>Full hybrid</span>
                  <span className="font-mono">{r.full_hybrid_auc.toFixed(2)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
