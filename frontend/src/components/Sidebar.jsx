import React from 'react';
import {
  Activity,
  BarChart3,
  FileSearch,
  Inbox,
  ShieldCheck,
  UserCheck,
  LogOut,
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'intake', label: 'Intake & Inspector', icon: Inbox },
  { id: 'queue', label: 'Review Queue', icon: FileSearch },
  { id: 'audit', label: 'Audit Trail', icon: Activity },
  { id: 'benchmarks', label: 'Benchmarks', icon: BarChart3 },
];

const ROLE_TABS = {
  BANK_INTEGRATION: ['intake'],
  SENIOR_REVIEWER: ['intake', 'queue'],
  COMPLIANCE_OFFICER: ['intake', 'queue', 'audit', 'benchmarks'],
};

export default function Sidebar({ activeTab, onSelectTab, pendingCount, user, onLogout }) {
  const visibleItems = NAV_ITEMS.filter((item) => ROLE_TABS[user?.role]?.includes(item.id));
  return (
    <aside className="w-64 shrink-0 bg-white border-r border-[#E4E7E1] flex flex-col justify-between min-h-screen sticky top-0">
      <div>
        {/* Brand */}
        <div className="px-5 py-5 border-b border-[#EEF0EC] flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-[#144535] text-white flex items-center justify-center shadow-sm">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[15px] font-semibold tracking-tight text-[#111815]">VeriDoc Forensics</div>
            <div className="text-[11px] text-[#66736D] font-medium">Banking AI & Tamper Suite</div>
          </div>
        </div>

        {/* Navigation */}
        <nav className="px-3 py-4 space-y-1">
          {visibleItems.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-[13.5px] font-medium transition-all ${
                  active
                    ? 'bg-[#EEF5F1] text-[#144535] shadow-[inset_0_0_0_1px_#D2E4DA]'
                    : 'text-[#4A5751] hover:bg-[#F4F6F3] hover:text-[#111815]'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className={`w-4 h-4 ${active ? 'text-[#144535]' : 'text-[#6D7A74]'}`} />
                  {item.label}
                </span>
                {item.id === 'queue' && pendingCount > 0 && (
                  <span className="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-amber-100 text-amber-800 tabular-nums">
                    {pendingCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Pipeline spec pill */}
        <div className="mx-3 mt-4 p-3.5 rounded-xl bg-[#F8FAF8] border border-[#E6EBE5]">
          <div className="text-[11px] uppercase tracking-wider font-semibold text-[#5E6D66] mb-2">
            Active Architecture
          </div>
          <ul className="space-y-1.5 text-[12px] text-[#3B4742]">
            <li className="flex items-center justify-between">
              <span>Classifier</span>
              <span className="font-mono text-[11px] text-[#144535] font-medium">ViT-B/16</span>
            </li>
            <li className="flex items-center justify-between">
              <span>OCR + NLP</span>
              <span className="font-mono text-[11px] text-[#144535] font-medium">EasyOCR / spaCy</span>
            </li>
            <li className="flex items-center justify-between">
              <span>Detector</span>
              <span className="font-mono text-[11px] text-[#144535] font-medium">4-Branch Hybrid</span>
            </li>
            <li className="flex items-center justify-between">
              <span>Thresholds</span>
              <span className="font-mono text-[11px] text-[#144535] font-medium">τ=(0.28, 0.78)</span>
            </li>
          </ul>
        </div>
      </div>

      {/* Signed-in User Footer */}
      <div className="p-3.5 border-t border-[#EEF0EC] bg-[#FAFBF9]">
        <div className="flex items-start gap-2.5">
          <div className="w-8 h-8 rounded-full bg-[#D6E7DF] text-[#144535] flex items-center justify-center shrink-0 mt-0.5">
            <UserCheck className="w-4 h-4" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="text-[12.5px] font-semibold text-[#111815] truncate">
              {user?.name || 'Senior Reviewer'}
            </div>
            <div className="text-[11px] text-[#66736D] font-mono truncate">
              {user?.role || 'SENIOR_REVIEWER'}
            </div>
            <button
              onClick={onLogout}
              className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-[#144535] hover:underline"
            >
              <LogOut className="h-3 w-3" /> Sign out
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}
