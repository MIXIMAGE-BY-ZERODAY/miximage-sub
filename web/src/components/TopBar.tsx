import React from 'react';
import { ArrowRight, Film, Subtitles } from 'lucide-react';
import { STUDIO_LOGO_URL } from '../engine/demoArtworks';

export type WorkspaceTab =
  | 'studio'
  | 'subtitles'
  | 'drive'
  | 'code'
  | 'architecture'
  | 'guide';

interface TopBarProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenRenderModal: () => void;
  isRendering: boolean;
  canRender: boolean;
  subtitleCueCount?: number;
}

const NAV_ITEMS: Array<{ key: WorkspaceTab; label: string }> = [
  { key: 'studio', label: '1. จัดการ VDO & คลื่นเสียง' },
  { key: 'subtitles', label: '2. ทำซับไตเติล & ฝังซับ' },
  { key: 'drive', label: 'Google Drive' },
  { key: 'code', label: 'GitHub Actions' },
  { key: 'architecture', label: 'สถาปัตยกรรม DSP' },
  { key: 'guide', label: 'คู่มือ' },
];

export const TopBar = React.memo<TopBarProps>(
  ({
    activeTab,
    onSelectTab,
    onOpenRenderModal,
    isRendering,
    canRender,
    subtitleCueCount = 0,
  }) => {
    return (
      <header className="metal-topbar-3d sticky top-0 z-30 shrink-0">
        <div className="max-w-[1440px] mx-auto px-3 sm:px-5 h-14 md:h-13 flex items-center justify-between gap-3">
          {/* Zone 1: Brand wordmark & Logo */}
          <button
            type="button"
            onClick={() => onSelectTab('studio')}
            className="flex items-center gap-2 text-base xl:text-lg font-bold tracking-tight text-engraved whitespace-nowrap shrink-0 hover:opacity-85 transition-opacity focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-900 rounded-xl px-1.5 py-0.5"
          >
            <span className="h-8 w-11 xl:h-9 xl:w-12 rounded-xl bg-white/95 border border-slate-400/70 shadow-[inset_0_1px_2px_rgba(15,23,42,0.16),0_1px_2px_rgba(255,255,255,0.8)] p-0.5 flex items-center justify-center shrink-0 overflow-hidden">
              <img
                src={STUDIO_LOGO_URL}
                alt="MixImage Studio Logo"
                referrerPolicy="no-referrer"
                className="w-full h-full object-contain"
              />
            </span>
            <span className="font-bold tracking-tight text-engraved">MixImage Studio</span>
          </button>

          {/* Zone 2: Clean single-line text navigation links */}
          <nav
            aria-label="เมนูหลัก"
            className="hidden md:flex items-center gap-2.5 lg:gap-4 xl:gap-5 overflow-x-auto"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => onSelectTab(item.key)}
                  aria-current={active ? 'page' : undefined}
                  className={`text-xs xl:text-sm font-semibold whitespace-nowrap shrink-0 py-1.5 border-b-2 transition-colors inline-flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-900 ${
                    active
                      ? 'border-[#0D1117] text-engraved'
                      : 'border-transparent text-engraved-sub hover:text-engraved hover:border-slate-500/70'
                  }`}
                >
                  <span>{item.label}</span>
                  {item.key === 'subtitles' && subtitleCueCount > 0 && (
                    <span className="px-1.5 py-0.2 rounded-full text-[10px] font-mono font-bold bg-slate-900 text-white">
                      {subtitleCueCount}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Quick Step Transition + Render Action */}
          <div className="flex items-center gap-2 shrink-0">
            {activeTab === 'studio' && (
              <button
                type="button"
                onClick={() => onSelectTab('subtitles')}
                className="hidden xl:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl metal-btn-3d text-xs font-bold whitespace-nowrap shrink-0 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-900"
              >
                <Subtitles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>ไปหน้า 2: ทำซับต่อ</span>
                <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              </button>
            )}

            <button
              type="button"
              onClick={onOpenRenderModal}
              disabled={!canRender || isRendering}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl metal-btn-active disabled:opacity-45 disabled:cursor-not-allowed text-xs xl:text-sm font-semibold whitespace-nowrap shrink-0 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-900"
            >
              <Film className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>
                {isRendering
                  ? 'กำลังเรนเดอร์...'
                  : activeTab === 'subtitles' && subtitleCueCount > 0
                    ? 'เรนเดอร์ .MP4 (พร้อมซับ)'
                    : 'เรนเดอร์ .MP4 / วิดีโอ'}
              </span>
            </button>
          </div>
        </div>

        {/* Mobile compact single-line nav bar */}
        <nav
          aria-label="เมนูหลักบนมือถือ"
          className="flex md:hidden items-center justify-between gap-1 px-3 pb-2 overflow-x-auto border-t border-slate-400/50 pt-1.5"
        >
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => onSelectTab(item.key)}
                aria-current={active ? 'page' : undefined}
                className={`text-[11px] font-semibold whitespace-nowrap shrink-0 px-2.5 py-1 rounded-lg transition-all ${
                  active ? 'metal-btn-active' : 'text-engraved-sub hover:text-engraved'
                }`}
              >
                {item.label}
                {item.key === 'subtitles' && subtitleCueCount > 0 ? ` (${subtitleCueCount})` : ''}
              </button>
            );
          })}
        </nav>
      </header>
    );
  }
);
