import React, { useRef, useState } from 'react';
import { FileText, Loader2, Sparkles, UploadCloud } from 'lucide-react';
import { api } from '../api/client';
import DocumentInspector from './DocumentInspector';

function riskPill(routing) {
  if (routing === 'CLEARED') return 'bg-emerald-50 text-emerald-700 border-emerald-200';
  if (routing === 'FLAGGED_FORGERY') return 'bg-rose-50 text-rose-700 border-rose-200';
  return 'bg-amber-50 text-amber-700 border-amber-200';
}

export default function IntakeWorkbench({
  documents,
  samples,
  selectedDoc,
  onSelectDoc,
  onUploaded,
  onDecisionSubmitted,
}) {
  const fileInputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [busyLabel, setBusyLabel] = useState('');
  const [error, setError] = useState('');

  const handleFiles = async (files) => {
    if (!files || files.length === 0) return;
    setError('');
    setBusyLabel(`Analyzing ${files[0].name}...`);
    try {
      const result = await api.uploadDocument(files[0]);
      onUploaded(result);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusyLabel('');
    }
  };

  const handleSample = async (name) => {
    setError('');
    setBusyLabel(`Running pipeline on ${name}...`);
    try {
      const result = await api.analyzeSample(name);
      onUploaded(result);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusyLabel('');
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left Intake Column (4 cols) */}
      <div className="lg:col-span-4 space-y-4">
        {/* Upload Card */}
        <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4 shadow-[0_1px_2px_rgba(17,24,21,0.03)]">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-[14.5px] font-semibold text-[#111815]">Bring a document in.</h2>
              <p className="text-[11.5px] text-[#66736D]">Start with a scanned ID, cheque, statement, or PDF.</p>
            </div>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              handleFiles(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-xl border-2 border-dashed p-6 text-center transition ${
              dragging
                ? 'border-[#144535] bg-[#EEF5F1]'
                : 'border-[#D5DCD4] bg-[#FAFBF9] hover:border-[#1B5E48] hover:bg-[#F3F7F4]'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.pdf,.webp,.tif,.tiff"
              className="hidden"
              onChange={(e) => handleFiles(e.target.files)}
            />
            {busyLabel ? (
              <div className="flex flex-col items-center gap-2 py-2">
                <Loader2 className="w-7 h-7 text-[#144535] animate-spin" />
                <div className="text-[12.5px] font-medium text-[#144535]">{busyLabel}</div>
                <div className="text-[11px] text-[#66736D]">Running OpenCV → ViT → EasyOCR → 4-Branch CNN</div>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-2">
                <div className="w-10 h-10 rounded-xl bg-white border border-[#E2E7E0] text-[#144535] flex items-center justify-center shadow-sm">
                  <UploadCloud className="w-5 h-5" />
                </div>
                <div className="text-[13px] font-semibold text-[#111815]">Drop file to begin verification</div>
                <div className="text-[11.5px] text-[#6D7A74]">Supports JPG, PNG, PDF, TIFF up to 25 MB</div>
              </div>
            )}
          </div>

          {error && (
            <div className="mt-3 text-[12px] text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
              {error}
            </div>
          )}

          {/* One-Click Synthetic Test Suite */}
          {samples && samples.length > 0 && (
            <div className="mt-4 pt-3.5 border-t border-[#EFF1ED]">
              <div className="flex items-center gap-1.5 text-[11.5px] font-semibold text-[#4A5751] mb-2">
                <Sparkles className="w-3.5 h-3.5 text-[#144535]" />
                Quick Test Samples (Synthetic Banking Docs)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {samples.map((name) => {
                  const isForged = name.includes('forged');
                  return (
                    <button
                      key={name}
                      disabled={Boolean(busyLabel)}
                      onClick={() => handleSample(name)}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition disabled:opacity-50 ${
                        isForged
                          ? 'bg-rose-50/70 border-rose-200 text-rose-800 hover:bg-rose-100/80'
                          : 'bg-[#F4F7F4] border-[#DCE3DC] text-[#283B32] hover:bg-[#E7EFE9]'
                      }`}
                    >
                      {name.replace(/\.(jpg|png)$/i, '').replaceAll('_', ' ')}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Recent Uploads History */}
        <div className="bg-white border border-[#E4E7E1] rounded-2xl p-4">
          <div className="flex items-center justify-between mb-2.5">
            <h3 className="text-[13px] font-semibold text-[#111815]">Recent Analyses</h3>
            <span className="text-[11px] text-[#6D7A74] font-mono">{documents.length} items</span>
          </div>
          {documents.length === 0 ? (
            <div className="text-[12px] text-[#6D7A74] py-4 text-center">
              No documents processed yet. Upload or run a sample above.
            </div>
          ) : (
            <div className="space-y-1.5 max-h-[380px] overflow-y-auto pr-1">
              {documents.map((d) => {
                const active = selectedDoc?.id === d.id;
                return (
                  <button
                    key={d.id}
                    onClick={() => onSelectDoc(d.id)}
                    className={`w-full text-left px-3 py-2.5 rounded-xl border transition flex items-center justify-between gap-2 ${
                      active
                        ? 'bg-[#EEF5F1] border-[#BFD8CA]'
                        : 'bg-[#FAFBF9] border-[#ECEFEA] hover:bg-[#F3F5F2]'
                    }`}
                  >
                    <div className="min-w-0 flex items-center gap-2.5">
                      <FileText className="w-4 h-4 text-[#144535] shrink-0" />
                      <div className="min-w-0">
                        <div className="text-[12.5px] font-semibold text-[#111815] truncate">{d.filename}</div>
                        <div className="text-[11px] text-[#616E68]">
                          {d.predicted_class || d.status} · s={(d.fused_score_s ?? 0).toFixed(2)}
                        </div>
                      </div>
                    </div>
                    <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border shrink-0 ${riskPill(d.routing_decision)}`}>
                      {d.routing_decision || d.status}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Right Inspector Column (8 cols) */}
      <div className="lg:col-span-8">
        <DocumentInspector doc={selectedDoc} onDecisionSubmitted={onDecisionSubmitted} />
      </div>
    </div>
  );
}
