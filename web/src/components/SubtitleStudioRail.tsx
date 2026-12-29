import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Check,
  Cloud,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  Film,
  HardDrive,
  Play,
  Plus,
  Power,
  RefreshCw,
  Sparkles,
  Subtitles,
  Trash2,
  Upload,
  Wand2,
  Zap,
} from 'lucide-react';
import {
  COLAB_GITHUB_NOTEBOOK_URL,
  RenderEngineMode,
  generateColabNotebookJson,
  getColabCell1LauncherPython,
  getSavedColabUrl,
  getSavedRenderEngineMode,
  saveColabUrl,
  saveRenderEngineMode,
  shutdownColabRuntime,
} from '../engine/colabBridge';
import {
  SUPPORTED_AUDIO_EXTENSIONS,
  SUPPORTED_VIDEO_EXTENSIONS,
  VideoAudioMode,
  formatTime,
} from '../engine/presets';
import {
  SUBTITLE_FONT_OPTIONS,
  SUBTITLE_PRESETS,
  SUPPORTED_SUBTITLE_EXTENSIONS,
  SubtitleConfig,
  SubtitleCue,
  SubtitleFontFamily,
  SubtitleMode,
} from '../engine/subtitles';
import {
  SAMPLE_SUNO_SHEET,
  cleanLyricsClient,
  decodeUploadedTextFile,
} from '../subtitleStudio/lyricsCleaner';
import {
  buildAudioPayloadForSubtitleSync,
  normalizeEndpointUrl,
  probeSubtitleServerHealth,
  runRemoteSubtitleJob,
} from '../subtitleStudio/apiClient';
import {
  downloadTextAsFile,
  resolveActiveSubtitleMediaInfo,
  serializeStudioCuesToSrt,
  serializeStudioCuesToVtt,
  validateStudioCues,
} from '../subtitleStudio/subtitleSerializer';
import type {
  EndpointCheckResult,
  LanguageKey,
  LyricsCleanOptions,
  MvTextPresetKey,
  WhisperModelName,
} from '../subtitleStudio/types';

const DEFAULT_LOCAL_API = 'http://127.0.0.1:8000';
const LS_LOCAL_API_URL = 'miximage_local_subtitle_api_v1';

export interface SubtitleStudioRailProps {
  // Linked media & timeline state from Page 1
  audioName: string;
  videoName: string | null;
  videoAudioMode?: VideoAudioMode;
  handedOffVideoName: string | null;
  isDemoAudio: boolean;
  sourceAudioFile: File | null;
  isUntrimmedFullSong: boolean;
  audioSamples: Float32Array | null;
  audioBuffer: AudioBuffer | null;
  audioSampleRate: number;
  startTime: number;
  effectiveDuration: number;
  currentTime: number;
  onSeek: (timeSec: number) => void;
  onUploadDirectVideo: (file: File) => Promise<void>;
  onUploadDirectAudio: (file: File) => Promise<void>;
  onBackToVideoStudio: () => void;
  onOpenRenderModal: () => void;
  onOpenGoogleDrive: () => void;

  // Shared Subtitle Burn-in & Cues state
  primarySubCues: SubtitleCue[];
  primarySubName: string | null;
  secondarySubCues: SubtitleCue[];
  secondarySubName: string | null;
  subtitleConfig: SubtitleConfig;
  subtitleError: string | null;
  onReplacePrimaryCues: (cues: SubtitleCue[], labelName: string) => void;
  onUploadSubtitleFile: (file: File, slot: 'primary' | 'secondary') => Promise<void>;
  onClearSubtitle: (slot: 'primary' | 'secondary') => void;
  onChangeSubtitleConfig: (cfg: SubtitleConfig) => void;
}

type SubPanelTab = 'ai_sync' | 'cue_editor' | 'burnin_style';

export const SubtitleStudioRail: React.FC<SubtitleStudioRailProps> = ({
  audioName,
  videoName,
  videoAudioMode = 'mute',
  handedOffVideoName,
  isDemoAudio,
  sourceAudioFile,
  isUntrimmedFullSong,
  audioSamples,
  audioBuffer,
  audioSampleRate,
  startTime,
  effectiveDuration,
  currentTime,
  onSeek,
  onUploadDirectVideo,
  onUploadDirectAudio,
  onBackToVideoStudio,
  onOpenRenderModal,
  onOpenGoogleDrive,
  primarySubCues,
  primarySubName,
  secondarySubCues,
  secondarySubName,
  subtitleConfig,
  subtitleError,
  onReplacePrimaryCues,
  onUploadSubtitleFile,
  onClearSubtitle,
  onChangeSubtitleConfig,
}) => {
  const [subTab, setSubTab] = useState<SubPanelTab>('ai_sync');

  // Shared Colab / Local Accelerator state (synced with Page 1 RenderExportModal)
  const [engineMode, setEngineMode] = useState<RenderEngineMode>(() =>
    getSavedRenderEngineMode()
  );
  const [colabUrl, setColabUrl] = useState<string>(() => getSavedColabUrl());
  const [localUrl, setLocalUrl] = useState<string>(() => {
    if (typeof window !== 'undefined' && window.location.port === '8000') {
      return window.location.origin;
    }
    return localStorage.getItem(LS_LOCAL_API_URL) || DEFAULT_LOCAL_API;
  });
  const [colabCheck, setColabCheck] = useState<EndpointCheckResult | null>(null);
  const [localCheck, setLocalCheck] = useState<EndpointCheckResult | null>(null);
  const [isCheckingServer, setIsCheckingServer] = useState<boolean>(false);
  const [colabLaunchNotice, setColabLaunchNotice] = useState<string | null>(null);

  const colabUrlRef = useRef<string>(colabUrl);
  colabUrlRef.current = colabUrl;
  const localUrlRef = useRef<string>(localUrl);
  localUrlRef.current = localUrl;

  // Lyrics & Suno Cleaner state
  const [rawLyrics, setRawLyrics] = useState<string>('');
  const [cleanedLyrics, setCleanedLyrics] = useState<string>('');
  const [cleanOpts, setCleanOpts] = useState<LyricsCleanOptions>({
    sliceFromLyricsHeader: true,
    stripBrackets: true,
    stripParentheses: true,
    stripSustainMarks: true,
  });
  const [showCleanFlags, setShowCleanFlags] = useState<boolean>(false);

  // AI Subtitle options
  const [mvTextPreset, setMvTextPreset] = useState<MvTextPresetKey>('pop_ballad');
  const [whisperModel, setWhisperModel] = useState<WhisperModelName>('large-v3-turbo');
  const [language, setLanguage] = useState<LanguageKey>('th');
  const [useDemucs, setUseDemucs] = useState<boolean>(true);
  const [breathingGapMs, setBreathingGapMs] = useState<number>(75);

  // Job Progress & Status
  const [isSyncing, setIsSyncing] = useState<boolean>(false);
  const [syncProgress, setSyncProgress] = useState<number>(0);
  const [syncMessage, setSyncMessage] = useState<string>('');
  const [aiError, setAiError] = useState<string | null>(null);
  const [aiWarnings, setAiWarnings] = useState<string[]>([]);
  const [showRawCodeMode, setShowRawCodeMode] = useState<'none' | 'srt' | 'vtt'>('none');

  // Optional override media file uploaded directly on Page 2
  const [directMediaFile, setDirectMediaFile] = useState<File | null>(null);

  // Clear stale directMediaFile if Page 1 / Render handoff replaces the active audio/video source
  useEffect(() => {
    if (directMediaFile && sourceAudioFile && sourceAudioFile !== directMediaFile) {
      setDirectMediaFile(null);
    }
  }, [directMediaFile, sourceAudioFile]);

  useEffect(() => {
    if (directMediaFile && handedOffVideoName && handedOffVideoName !== directMediaFile.name) {
      setDirectMediaFile(null);
    }
  }, [directMediaFile, handedOffVideoName]);

  const directMediaInputRef = useRef<HTMLInputElement | null>(null);
  const txtLyricsInputRef = useRef<HTMLInputElement | null>(null);
  const subPrimaryInputRef = useRef<HTMLInputElement | null>(null);
  const subSecondaryInputRef = useRef<HTMLInputElement | null>(null);

  // Stable server health check (does NOT re-fire on every keystroke!)
  const checkServers = useCallback(
    async (overrideColab?: string, overrideLocal?: string) => {
      setIsCheckingServer(true);
      const targetColab = (
        overrideColab !== undefined ? overrideColab : colabUrlRef.current
      ).trim();
      const rawLocal = overrideLocal !== undefined ? overrideLocal : localUrlRef.current;
      const effectiveLocal =
        window.location.port === '8000'
          ? window.location.origin
          : rawLocal.trim() || DEFAULT_LOCAL_API;

      const [cRes, lRes] = await Promise.all([
        targetColab
          ? probeSubtitleServerHealth(targetColab, 9000)
          : Promise.resolve<EndpointCheckResult | null>(null),
        probeSubtitleServerHealth(effectiveLocal, 3000),
      ]);
      setColabCheck(cRes);
      setLocalCheck(lRes);
      setIsCheckingServer(false);
    },
    []
  );

  // Probe once when opening Page 2
  useEffect(() => {
    void checkServers();
  }, [checkServers]);

  const handleChangeEngineMode = (mode: RenderEngineMode) => {
    setEngineMode(mode);
    saveRenderEngineMode(mode);
    setAiError(null);
  };

  const handleDownloadUnifiedColabNotebook = () => {
    const json = generateColabNotebookJson();
    const blob = new Blob([json], { type: 'application/x-ipynb+json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'MixImage_Studio_Colab_GPU.ipynb';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleOneClickColabWithCodeCopy = async () => {
    const code = getColabCell1LauncherPython();
    let copied = false;
    try {
      await navigator.clipboard.writeText(code);
      copied = true;
    } catch {
      copied = false;
    }
    window.open('https://colab.research.google.com/#create=true', '_blank', 'noopener,noreferrer');
    if (copied) {
      setColabLaunchNotice(
        'คัดลอกโค้ดเซิร์ฟเวอร์ (VDO 3D + ซับ AI) ให้แล้ว! ในแท็บ Colab ที่เปิดขึ้น กด Ctrl+V วางลงในเซลล์ เลือก T4/L4 GPU แล้วกด ▶ Run ได้เลย'
      );
    } else {
      handleDownloadUnifiedColabNotebook();
      setColabLaunchNotice(
        'ดาวน์โหลดไฟล์ MixImage_Studio_Colab_GPU.ipynb ให้แล้ว! ในหน้า Colab ไปที่เมนู File → Upload notebook เพื่อเปิดรันได้เลย'
      );
    }
  };

  // Live lyrics cleaning
  const cleanedStats = useMemo(
    () => cleanLyricsClient(rawLyrics, cleanOpts),
    [rawLyrics, cleanOpts]
  );

  const applyRawLyricsAndClean = useCallback(
    (nextRaw: string, opts: LyricsCleanOptions = cleanOpts) => {
      setRawLyrics(nextRaw);
      const res = cleanLyricsClient(nextRaw, opts);
      setCleanedLyrics(res.cleanedText);
    },
    [cleanOpts]
  );

  const cleanedLineCount = useMemo(
    () =>
      cleanedLyrics
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean).length,
    [cleanedLyrics]
  );

  const activeMediaInfo = useMemo(
    () =>
      resolveActiveSubtitleMediaInfo({
        directMediaName: directMediaFile?.name ?? null,
        handedOffVideoName,
        videoName,
        videoAudioMode,
        audioName,
        isDemoAudio,
      }),
    [directMediaFile, handedOffVideoName, videoName, videoAudioMode, audioName, isDemoAudio]
  );
  const activeMediaStem = activeMediaInfo.stem;

  const songPlayheadSec = startTime + currentTime;
  const cueIssues = useMemo(() => validateStudioCues(primarySubCues), [primarySubCues]);
  const srtCode = useMemo(
    () => serializeStudioCuesToSrt(primarySubCues, startTime),
    [primarySubCues, startTime]
  );
  const vttCode = useMemo(
    () => serializeStudioCuesToVtt(primarySubCues, startTime),
    [primarySubCues, startTime]
  );

  const handleDirectMediaUpload = async (file: File | undefined) => {
    if (!file) return;
    setDirectMediaFile(file);
    setAiError(null);
    const isVid =
      file.type.startsWith('video/') ||
      SUPPORTED_VIDEO_EXTENSIONS.some((ext) => file.name.toLowerCase().endsWith(ext));
    if (isVid) {
      await onUploadDirectVideo(file);
    } else {
      await onUploadDirectAudio(file);
    }
  };

  const resolveSubtitleBackend = async (): Promise<{ url: string; label: string }> => {
    const normColab = normalizeEndpointUrl(colabUrl);
    const normLocal = normalizeEndpointUrl(
      window.location.port === '8000' ? window.location.origin : localUrl || DEFAULT_LOCAL_API
    );

    if (engineMode === 'colab') {
      if (!normColab) {
        throw new Error(
          'กรุณาวางลิงก์ https://xxxx.trycloudflare.com จาก Google Colab ในช่อง Colab Server (หรือสลับเป็นโหมด "บนเครื่อง")'
        );
      }
      const c = await probeSubtitleServerHealth(normColab, 9000);
      setColabCheck(c);
      if (!c.online || !c.subtitleReady) {
        if (localCheck?.online && localCheck.subtitleReady) {
          throw new Error(
            `${c.errorTh || 'เชื่อมต่อ Colab ไม่ได้'} — 💡 พบเซิร์ฟเวอร์บนเครื่อง (127.0.0.1:8000) เปิดพร้อมอยู่ สามารถกดปุ่ม "อัตโนมัติ" หรือ "บนเครื่อง" เพื่อซิงค์ได้ทันที`
          );
        }
        throw new Error(
          c.errorTh ||
            'ไม่สามารถเชื่อมต่อระบบซิงค์ซับบน Colab GPU ได้ กรุณาตรวจสอบว่าเซลล์ Colab ยังรันอยู่'
        );
      }
      return {
        url: c.baseUrl,
        label: `Colab GPU (${c.health?.gpu_name || 'CUDA'})`,
      };
    }

    if (engineMode === 'local') {
      const l = await probeSubtitleServerHealth(normLocal, 3500);
      setLocalCheck(l);
      if (!l.online || !l.subtitleReady) {
        throw new Error(
          'ไม่พบเซิร์ฟเวอร์ซิงค์ซับบนเครื่อง (127.0.0.1:8000) — กรุณาเปิดไฟล์ start_local_server.bat หรือรัน python server.py'
        );
      }
      return {
        url: l.baseUrl,
        label: `บนเครื่อง (${l.health?.gpu_name || l.health?.device.toUpperCase() || 'Local'})`,
      };
    }

    // Auto mode: Colab GPU first -> Local Python server fallback
    if (normColab) {
      const c = await probeSubtitleServerHealth(normColab, 7500);
      setColabCheck(c);
      if (c.online && c.subtitleReady) {
        return {
          url: c.baseUrl,
          label: `Colab GPU (${c.health?.gpu_name || 'T4/L4'})`,
        };
      }
    }

    const l = await probeSubtitleServerHealth(normLocal, 3500);
    setLocalCheck(l);
    if (l.online && l.subtitleReady) {
      return {
        url: l.baseUrl,
        label: `บนเครื่อง (${l.health?.gpu_name || l.health?.device.toUpperCase() || 'CPU'})`,
      };
    }

    throw new Error(
      'ยังไม่พบเซิร์ฟเวอร์ AI ซิงค์ซับที่ออนไลน์ — กดปุ่ม "เปิด Colab GPU (คัดลอกโค้ด 1 คลิก)" ไปวางรันบน Colab หรือเปิด start_local_server.bat บนเครื่อง'
    );
  };

  const handleRunAiSubtitleSync = async () => {
    if (!directMediaFile && !sourceAudioFile && !audioSamples) {
      setAiError(
        'ยังไม่มีไฟล์เสียงหรือวิดีโอ — กรุณาเลือกไฟล์เพลง/VDO จากหน้า 1 หรือกดอัปโหลดไฟล์ด้านบน'
      );
      return;
    }

    setAiError(null);
    setAiWarnings([]);
    setIsSyncing(true);
    setSyncProgress(0.02);
    setSyncMessage('กำลังตรวจสอบเซิร์ฟเวอร์ AI ซิงค์ซับไตเติล...');

    try {
      const target = await resolveSubtitleBackend();
      setSyncMessage(`เชื่อมต่อ ${target.label} สำเร็จ กำลังเตรียมไฟล์เสียง...`);

      const { file: fileToUpload, trimOffsetSec } = buildAudioPayloadForSubtitleSync({
        directMediaFile,
        sourceAudioFile,
        isUntrimmedFullSong,
        audioSamples,
        audioBuffer,
        audioSampleRate,
        startTimeSec: startTime,
        durationSec: effectiveDuration,
        sourceName: activeMediaInfo.sourceName,
      });

      const result = await runRemoteSubtitleJob({
        baseUrl: target.url,
        mediaFile: fileToUpload,
        rawLyrics,
        cleanedLyrics,
        preset: mvTextPreset,
        modelName: whisperModel,
        language,
        useVocalSeparation: useDemucs,
        breathingGapMs,
        onProgress: (prog, msg) => {
          setSyncProgress(prog);
          setSyncMessage(msg);
        },
      });

      const studioCues: SubtitleCue[] = result.cues.map((c) => ({
        startSec: Number((trimOffsetSec + c.start).toFixed(3)),
        endSec: Number((trimOffsetSec + c.end).toFixed(3)),
        text: c.text,
      }));

      onReplacePrimaryCues(studioCues, `${activeMediaStem}.srt`);
      onChangeSubtitleConfig({ ...subtitleConfig, enabled: true });

      if (result.cleaned_lyrics && !cleanedLyrics.trim()) {
        setCleanedLyrics(result.cleaned_lyrics);
      }
      setAiWarnings(result.warnings || []);
      setSubTab('cue_editor');
    } catch (err) {
      setAiError(err instanceof Error ? err.message : 'ซิงค์ซับไตเติลไม่สำเร็จ');
    } finally {
      setIsSyncing(false);
    }
  };

  // Cue Editor helpers
  const updateSingleCue = (idx: number, patch: Partial<SubtitleCue>) => {
    const next = primarySubCues.map((c, i) => (i === idx ? { ...c, ...patch } : c));
    onReplacePrimaryCues(next, primarySubName || `${activeMediaStem}.srt`);
  };

  const nudgeAllTimings = (deltaMs: number) => {
    const delta = deltaMs / 1000;
    const next = primarySubCues.map((c) => {
      const s = Math.max(0, Number((c.startSec + delta).toFixed(3)));
      const e = Math.max(Number((s + 0.15).toFixed(3)), Number((c.endSec + delta).toFixed(3)));
      return { ...c, startSec: s, endSec: e };
    });
    onReplacePrimaryCues(next, primarySubName || `${activeMediaStem}.srt`);
  };

  const addCueAtPlayhead = () => {
    const s = Number(songPlayheadSec.toFixed(3));
    const e = Number((s + 2.5).toFixed(3));
    const next = [...primarySubCues, { startSec: s, endSec: e, text: 'ข้อความซับท่อนใหม่' }].sort(
      (a, b) => a.startSec - b.startSec
    );
    onReplacePrimaryCues(next, primarySubName || `${activeMediaStem}.srt`);
  };

  const removeCueAt = (idx: number) => {
    const next = primarySubCues.filter((_, i) => i !== idx);
    onReplacePrimaryCues(next, primarySubName || `${activeMediaStem}.srt`);
  };

  const updateBurnin = (patch: Partial<SubtitleConfig>) => {
    onChangeSubtitleConfig({ ...subtitleConfig, ...patch });
  };

  return (
    <aside className="metal-panel-3d rounded-[24px] p-3.5 sm:p-4 flex flex-col gap-2.5 lg:h-full lg:overflow-y-auto">
      {/* Step 2 Header & Linked Media Bar */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="px-2 py-0.5 rounded-lg metal-btn-active text-[10.5px] font-mono font-bold shrink-0">
            STEP 2/2
          </span>
          <h2 className="text-xs sm:text-sm font-bold text-engraved truncate">
            สตูดิโอทำซับไตเติล AI &amp; ฝังซับ MV
          </h2>
        </div>
        <button
          type="button"
          onClick={onBackToVideoStudio}
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-xl metal-btn-3d text-[11px] font-semibold shrink-0"
        >
          <ArrowLeft className="w-3 h-3" aria-hidden="true" />
          <span>กลับหน้า 1 (VDO)</span>
        </button>
      </div>

      {/* Active VDO / Audio Source Summary from Page 1 (single-line truncated, zero awkward wrapping) */}
      <div className="metal-well-3d rounded-xl p-2.5 flex items-center justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div
            className="text-[11px] font-bold text-engraved truncate"
            title={activeMediaInfo.badgeText}
          >
            {activeMediaInfo.badgeText}
          </div>
          <div
            className="text-[10.5px] text-engraved-sub font-mono truncate"
            title={`${activeMediaStem}.srt`}
          >
            ช่วงซิงค์: {formatTime(startTime)} → {formatTime(startTime + effectiveDuration)} (
            {effectiveDuration.toFixed(1)} วิ) · ไฟล์ซับ: {activeMediaStem}.srt
          </div>
        </div>

        <button
          type="button"
          onClick={() => directMediaInputRef.current?.click()}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl metal-btn-3d text-[11px] font-semibold shrink-0"
        >
          <Upload className="w-3 h-3" aria-hidden="true" />
          <span>เลือกไฟล์ VDO/เพลงอื่น</span>
        </button>
        <input
          ref={directMediaInputRef}
          type="file"
          accept={[...SUPPORTED_VIDEO_EXTENSIONS, ...SUPPORTED_AUDIO_EXTENSIONS].join(',')}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleDirectMediaUpload(f);
            e.target.value = '';
          }}
        />
      </div>

      {/* 3 Sub-Tabs inside Page 2 */}
      <div className="grid grid-cols-3 p-1 metal-well-3d rounded-xl gap-1">
        <button
          type="button"
          onClick={() => setSubTab('ai_sync')}
          className={`py-1.5 px-2 rounded-lg text-[11px] font-bold transition-all truncate ${
            subTab === 'ai_sync' ? 'metal-btn-active' : 'text-engraved-sub hover:text-engraved'
          }`}
        >
          🤖 1. ซิงค์ซับ AI
        </button>
        <button
          type="button"
          onClick={() => setSubTab('cue_editor')}
          className={`py-1.5 px-2 rounded-lg text-[11px] font-bold transition-all truncate ${
            subTab === 'cue_editor' ? 'metal-btn-active' : 'text-engraved-sub hover:text-engraved'
          }`}
        >
          ✏️ 2. แก้ซับ / .SRT ({primarySubCues.length})
        </button>
        <button
          type="button"
          onClick={() => setSubTab('burnin_style')}
          className={`py-1.5 px-2 rounded-lg text-[11px] font-bold transition-all truncate ${
            subTab === 'burnin_style'
              ? 'metal-btn-active'
              : 'text-engraved-sub hover:text-engraved'
          }`}
        >
          🎨 3. ฝังซับ &amp; .MP4
        </button>
      </div>

      {/* ==================== TAB 1: AI SUBTITLE SYNC & SUNO CLEANER ==================== */}
      {subTab === 'ai_sync' && (
        <div className="flex flex-col gap-2.5">
          {/* Shared Colab GPU <-> Local Accelerator Box */}
          <div className="metal-well-3d rounded-2xl p-3 flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold text-engraved flex items-center gap-1.5 truncate">
                <Zap className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span className="truncate">ตัวเร่ง AI ซิงค์ซับ (ใช้ลิงก์ Colab เดียวกับหน้า 1)</span>
              </span>
              {engineMode !== 'local' ? (
                <span
                  className={`text-[10px] font-bold px-2 py-0.5 rounded-full shrink-0 ${
                    colabCheck?.online && colabCheck.subtitleReady
                      ? 'bg-emerald-200/85 text-emerald-950 border border-emerald-600/40'
                      : 'bg-amber-200/85 text-amber-950 border border-amber-600/40'
                  }`}
                >
                  {colabCheck?.online && colabCheck.subtitleReady
                    ? `🟢 ${colabCheck.health?.gpu_name || 'Colab GPU'}`
                    : '⚪ Colab ออฟไลน์'}
                </span>
              ) : (
                <span
                  className={`text-[10px] font-bold px-2 py-0.5 rounded-full shrink-0 ${
                    localCheck?.online
                      ? 'bg-emerald-200/85 text-emerald-950 border border-emerald-600/40'
                      : 'bg-amber-200/85 text-amber-950 border border-amber-600/40'
                  }`}
                >
                  {localCheck?.online ? '🟢 บนเครื่องพร้อมใช้' : '⚪ ยังไม่เปิด Server'}
                </span>
              )}
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                onClick={() => handleChangeEngineMode('auto')}
                className={`px-2 py-1.5 rounded-xl text-[11px] font-bold flex items-center justify-center gap-1 ${
                  engineMode === 'auto' ? 'metal-btn-active' : 'metal-btn-3d'
                }`}
              >
                <Zap className="w-3 h-3" />
                <span>อัตโนมัติ</span>
              </button>
              <button
                type="button"
                onClick={() => handleChangeEngineMode('colab')}
                className={`px-2 py-1.5 rounded-xl text-[11px] font-bold flex items-center justify-center gap-1 ${
                  engineMode === 'colab' ? 'metal-btn-active' : 'metal-btn-3d'
                }`}
              >
                <Cloud className="w-3 h-3" />
                <span>Colab GPU</span>
              </button>
              <button
                type="button"
                onClick={() => handleChangeEngineMode('local')}
                className={`px-2 py-1.5 rounded-xl text-[11px] font-bold flex items-center justify-center gap-1 ${
                  engineMode === 'local' ? 'metal-btn-active' : 'metal-btn-3d'
                }`}
              >
                <Cpu className="w-3 h-3" />
                <span>บนเครื่อง</span>
              </button>
            </div>

            {engineMode !== 'local' ? (
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center gap-1.5">
                  <input
                    type="url"
                    placeholder="วางลิงก์ https://xxxx.trycloudflare.com หรือ .lhr.life จาก Colab"
                    value={colabUrl}
                    onChange={(e) => {
                      setColabUrl(e.target.value);
                      setColabCheck(null);
                    }}
                    onBlur={() => {
                      const saved = saveColabUrl(colabUrl);
                      if (saved !== colabUrl) {
                        setColabUrl(saved);
                      }
                      if (saved) {
                        void checkServers(saved);
                      }
                    }}
                    onPaste={(e) => {
                      const pasted = e.clipboardData.getData('text');
                      if (
                        pasted &&
                        (pasted.includes('trycloudflare.com') ||
                          pasted.includes('lhr.life') ||
                          pasted.includes('http'))
                      ) {
                        e.preventDefault();
                        const saved = saveColabUrl(pasted);
                        setColabUrl(saved);
                        colabUrlRef.current = saved;
                        void checkServers(saved);
                      }
                    }}
                    className="flex-1 min-w-0 px-2.5 py-1.5 rounded-xl bg-white/75 border border-slate-500/40 text-xs font-mono text-slate-900 focus:outline-none focus:border-slate-900"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      const saved = saveColabUrl(colabUrl);
                      setColabUrl(saved);
                      colabUrlRef.current = saved;
                      void checkServers(saved);
                    }}
                    disabled={isCheckingServer}
                    className="px-2.5 py-1.5 rounded-xl metal-btn-3d text-[11px] font-bold shrink-0 inline-flex items-center gap-1"
                  >
                    <RefreshCw
                      className={`w-3 h-3 ${isCheckingServer ? 'animate-spin' : ''}`}
                    />
                    <span>ทดสอบ</span>
                  </button>
                  {colabCheck?.online && (
                    <button
                      type="button"
                      title="สั่งปิดและคืนโควตา Google Colab GPU ทันที"
                      onClick={async () => {
                        await shutdownColabRuntime(colabUrl);
                        setColabCheck(null);
                        setColabLaunchNotice(
                          'ส่งคำสั่งปิดเครื่องและคืนโควตา Colab GPU เรียบร้อยแล้ว'
                        );
                      }}
                      className="px-2 py-1.5 rounded-xl metal-btn-3d text-[11px] font-bold text-rose-900 shrink-0 inline-flex items-center gap-1"
                    >
                      <Power className="w-3 h-3" />
                      <span>ปิด Colab</span>
                    </button>
                  )}
                </div>

                {colabCheck?.online && colabCheck.subtitleReady && (
                  <>
                    <p className="text-[10.5px] text-emerald-950 font-semibold">
                      ✅ เชื่อมต่อ Colab สำเร็จ: {colabCheck.health?.gpu_name || 'CUDA GPU'}
                      {colabCheck.health?.vram_gb ? ` (${colabCheck.health.vram_gb} GB VRAM)` : ''}{' '}
                      · พร้อมแยกเสียง Demucs + ซิงค์ซับ AI
                    </p>
                    {colabCheck.health?.runtime === 'colab' &&
                      colabCheck.health?.version !== '1.3.0' && (
                        <div className="rounded-xl bg-amber-200/85 border border-amber-700/50 p-2 text-[10.5px] text-amber-950 font-semibold leading-snug">
                          ⚠️ แท็บ Colab ที่เปิดอยู่ยังเป็น<strong>เวอร์ชันเก่า</strong>{' '}
                          (ยังไม่มีแพตช์ CUDA 12 libcublas สำหรับ Faster-Whisper) — กรุณา
                          <strong>ปิดแท็บ Colab เก่า</strong> แล้วกดปุ่ม{' '}
                          <strong>&ldquo;เปิด Google Colab GPU (1 คลิก)&rdquo;</strong>{' '}
                          ด้านล่างเพื่อรันตัวใหม่ล่าสุดครับ
                        </div>
                      )}
                  </>
                )}

                {colabCheck && !colabCheck.subtitleReady && (
                  <p className="text-[10.5px] text-amber-950 font-semibold leading-snug">
                    ⚠️ {colabCheck.errorTh}
                  </p>
                )}

                {/* Smart 1-click Local Server recovery when Colab is offline but 127.0.0.1:8000 is live */}
                {(!colabCheck || !colabCheck.subtitleReady) &&
                  localCheck?.online &&
                  localCheck.subtitleReady && (
                    <div className="rounded-xl bg-emerald-200/80 border border-emerald-700/40 px-2.5 py-1.5 flex items-center justify-between gap-2 text-[10.5px] text-emerald-950 font-semibold">
                      <span className="truncate">
                        🟢 พบเซิร์ฟเวอร์ AI บนเครื่องเปิดพร้อมอยู่ ({localCheck.health?.device.toUpperCase()})
                      </span>
                      {engineMode === 'colab' ? (
                        <button
                          type="button"
                          onClick={() => handleChangeEngineMode('auto')}
                          className="px-2 py-0.5 rounded-lg metal-btn-active text-[10px] font-bold shrink-0"
                        >
                          สลับใช้โหมดอัตโนมัติ
                        </button>
                      ) : (
                        <span className="text-[10px] font-bold shrink-0">✓ พร้อมรับงานทันที</span>
                      )}
                    </div>
                  )}

                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  <a
                    href={COLAB_GITHUB_NOTEBOOK_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl metal-btn-active text-[11px] font-bold"
                  >
                    <ExternalLink className="w-3 h-3" />
                    <span>เปิด Google Colab GPU (1 คลิก)</span>
                  </a>
                  <button
                    type="button"
                    onClick={() => void handleOneClickColabWithCodeCopy()}
                    className="inline-flex items-center gap-1 px-2 py-1.5 rounded-xl metal-btn-3d text-[11px] font-semibold"
                    title="คัดลอกโค้ด Python เซลล์เดียวและเปิดหน้า Colab เปล่า"
                  >
                    <Copy className="w-3 h-3" />
                    <span>คัดลอกโค้ด</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleDownloadUnifiedColabNotebook}
                    className="inline-flex items-center gap-1 px-2 py-1.5 rounded-xl metal-btn-3d text-[11px] font-semibold"
                  >
                    <Download className="w-3 h-3" />
                    <span>.ipynb</span>
                  </button>
                </div>

                {colabLaunchNotice && (
                  <div className="rounded-xl bg-emerald-200/85 border border-emerald-700/45 p-2 text-[10.5px] text-emerald-950 font-semibold flex items-start gap-1.5 leading-snug">
                    <Check className="w-3.5 h-3.5 shrink-0 mt-0.5 text-emerald-800" />
                    <span>{colabLaunchNotice}</span>
                  </div>
                )}
              </div>
            ) : (
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center gap-1.5">
                  <input
                    type="url"
                    value={localUrl}
                    onChange={(e) => {
                      setLocalUrl(e.target.value);
                      localStorage.setItem(LS_LOCAL_API_URL, e.target.value);
                    }}
                    className="flex-1 min-w-0 px-2.5 py-1.5 rounded-xl bg-white/75 border border-slate-500/40 text-xs font-mono text-slate-900"
                  />
                  <button
                    type="button"
                    onClick={() => void checkServers(undefined, localUrl)}
                    disabled={isCheckingServer}
                    className="px-2.5 py-1.5 rounded-xl metal-btn-3d text-[11px] font-bold shrink-0 inline-flex items-center gap-1"
                  >
                    <RefreshCw
                      className={`w-3 h-3 ${isCheckingServer ? 'animate-spin' : ''}`}
                    />
                    <span>ทดสอบ</span>
                  </button>
                </div>
                <p className="text-[10.5px] text-engraved-sub">
                  {localCheck?.online
                    ? `✅ พร้อมใช้งานทันที: ${localCheck.health?.hardware_summary_th}`
                    : '💡 เปิดไฟล์ start_local_server.bat หรือรัน python server.py บนเครื่อง'}
                </p>
              </div>
            )}
          </div>

          {/* Suno Prompt Sheet & Raw Lyrics Input */}
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="text-xs font-bold text-engraved">
                📝 วางใบงาน Suno หรือเนื้อเพลง (เว้นว่าง = แกะเนื้ออัตโนมัติ)
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => txtLyricsInputRef.current?.click()}
                  className="px-2 py-1 rounded-lg metal-btn-3d text-[10.5px] font-semibold"
                >
                  อัปโหลด .txt
                </button>
                <input
                  ref={txtLyricsInputRef}
                  type="file"
                  accept=".txt"
                  className="hidden"
                  onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      const txt = await decodeUploadedTextFile(f);
                      applyRawLyricsAndClean(txt);
                    }
                    e.target.value = '';
                  }}
                />
                <button
                  type="button"
                  onClick={() => applyRawLyricsAndClean(SAMPLE_SUNO_SHEET)}
                  className="px-2 py-1 rounded-lg metal-btn-3d text-[10.5px] font-semibold"
                >
                  ตัวอย่างใบงาน Suno
                </button>
                {(rawLyrics || cleanedLyrics) && (
                  <button
                    type="button"
                    onClick={() => {
                      setRawLyrics('');
                      setCleanedLyrics('');
                    }}
                    className="px-2 py-1 rounded-lg metal-btn-3d text-[10.5px] font-semibold text-rose-900"
                  >
                    ล้าง
                  </button>
                )}
              </div>
            </div>

            <textarea
              rows={3}
              placeholder="วางใบงาน Suno (*ชื่อเพลง, *สไตร์, *เนกทีป, *เนื้อเพลง, [Verse], (ร้องเบาๆ), ~~~) ที่นี่..."
              value={rawLyrics}
              onChange={(e) => applyRawLyricsAndClean(e.target.value)}
              className="w-full px-2.5 py-2 rounded-xl bg-white/80 border border-slate-500/45 text-xs text-slate-900 leading-relaxed focus:outline-none focus:border-slate-900"
            />

            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-bold text-engraved">
                {cleanedLineCount > 0
                  ? `🎯 ซิงค์ตามเนื้อเพลง 100% (${cleanedLineCount} บรรทัด${
                      cleanedStats.removedTagsCount > 0
                        ? ` · ลบแท็ก ${cleanedStats.removedTagsCount} จุด`
                        : ''
                    })`
                  : '🎙️ โหมดแกะเนื้อร้องอัตโนมัติ (Auto Transcribe)'}
              </span>
              <button
                type="button"
                onClick={() => setShowCleanFlags((v) => !v)}
                className="text-[10.5px] font-semibold text-engraved underline"
              >
                ตัวกรองแท็ก
              </button>
            </div>

            {showCleanFlags && (
              <div className="metal-well-3d rounded-xl p-2 grid grid-cols-2 gap-1.5 text-[10.5px] font-semibold text-engraved">
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={cleanOpts.sliceFromLyricsHeader}
                    onChange={(e) => {
                      const next = { ...cleanOpts, sliceFromLyricsHeader: e.target.checked };
                      setCleanOpts(next);
                      applyRawLyricsAndClean(rawLyrics, next);
                    }}
                  />
                  <span>ตัดหัวข้อ *สไตร์ / *เนื้อเพลง</span>
                </label>
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={cleanOpts.stripBrackets}
                    onChange={(e) => {
                      const next = { ...cleanOpts, stripBrackets: e.target.checked };
                      setCleanOpts(next);
                      applyRawLyricsAndClean(rawLyrics, next);
                    }}
                  />
                  <span>ลบ [...] ทั้งหมด</span>
                </label>
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={cleanOpts.stripParentheses}
                    onChange={(e) => {
                      const next = { ...cleanOpts, stripParentheses: e.target.checked };
                      setCleanOpts(next);
                      applyRawLyricsAndClean(rawLyrics, next);
                    }}
                  />
                  <span>ลบ (...) ทั้งหมด</span>
                </label>
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={cleanOpts.stripSustainMarks}
                    onChange={(e) => {
                      const next = { ...cleanOpts, stripSustainMarks: e.target.checked };
                      setCleanOpts(next);
                      applyRawLyricsAndClean(rawLyrics, next);
                    }}
                  />
                  <span>ลบเครื่องหมายลากเสียง ~</span>
                </label>
              </div>
            )}

            <textarea
              rows={3}
              placeholder="ตัวอย่างเนื้อเพลงที่ทำความสะอาดแล้ว (แก้ไขคำได้โดยตรงก่อนเริ่มซิงค์)..."
              value={cleanedLyrics}
              onChange={(e) => setCleanedLyrics(e.target.value)}
              className="w-full px-2.5 py-2 rounded-xl metal-well-3d text-xs text-slate-950 font-medium leading-relaxed focus:outline-none focus:border-slate-900"
            />
          </div>

          {/* MV Text Preset & AI Model Settings */}
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => setMvTextPreset('pop_ballad')}
              className={`p-2 rounded-xl text-left transition-all ${
                mvTextPreset === 'pop_ballad' ? 'metal-btn-active' : 'metal-btn-3d'
              }`}
            >
              <div className="text-[11px] font-bold">Pop / Ballad (1 บรรทัด)</div>
              <div className="text-[10px] opacity-80">~15–38 ตัวอักษร · ไม่ฉีกคำไทย</div>
            </button>
            <button
              type="button"
              onClick={() => setMvTextPreset('rap_fast')}
              className={`p-2 rounded-xl text-left transition-all ${
                mvTextPreset === 'rap_fast' ? 'metal-btn-active' : 'metal-btn-3d'
              }`}
            >
              <div className="text-[11px] font-bold">Rap / Fast Bars (2 บรรทัด)</div>
              <div className="text-[10px] opacity-80">~38–44 ตัวอักษร/บรรทัด สมดุล</div>
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="text-[10.5px] font-bold text-engraved-sub block mb-1">
                โมเดล Faster-Whisper
              </label>
              <select
                value={whisperModel}
                onChange={(e) => setWhisperModel(e.target.value as WhisperModelName)}
                className="w-full px-2 py-1.5 rounded-xl metal-well-3d text-xs font-semibold text-engraved"
              >
                <option value="large-v3-turbo">large-v3-turbo (เร็ว+แม่น แนะนำ)</option>
                <option value="large-v3">large-v3 (ละเอียดสูงสุด)</option>
                <option value="medium">medium (สมดุล)</option>
                <option value="small">small (เบา/ทดสอบ CPU)</option>
              </select>
            </div>
            <div>
              <label className="text-[10.5px] font-bold text-engraved-sub block mb-1">
                ภาษา &amp; แยกเสียงร้อง
              </label>
              <div className="flex gap-1">
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as LanguageKey)}
                  className="flex-1 min-w-0 px-2 py-1.5 rounded-xl metal-well-3d text-xs font-semibold text-engraved"
                >
                  <option value="th">ไทย / ปนอังกฤษ</option>
                  <option value="auto">Auto</option>
                  <option value="en">English</option>
                </select>
                <button
                  type="button"
                  onClick={() => setUseDemucs((v) => !v)}
                  title="แยกเสียงร้องออกจากดนตรีด้วย Demucs htdemucs"
                  className={`px-2 py-1.5 rounded-xl text-[10.5px] font-bold shrink-0 ${
                    useDemucs ? 'metal-btn-active' : 'metal-btn-3d'
                  }`}
                >
                  {useDemucs ? '🎤 Demucs' : 'ปิด Demucs'}
                </button>
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="text-engraved-sub font-semibold">
              ช่องไฟหายใจระหว่างซับ (Breathing Gap):
            </span>
            <div className="flex items-center gap-2">
              <input
                type="range"
                min={50}
                max={140}
                step={5}
                value={breathingGapMs}
                onChange={(e) => setBreathingGapMs(Number(e.target.value))}
                className="w-28 h-1.5 bg-slate-500/45 rounded-lg appearance-none cursor-pointer accent-slate-900"
              />
              <span className="font-mono font-bold text-engraved w-12 text-right">
                {breathingGapMs}ms
              </span>
            </div>
          </div>

          {aiError && (
            <p
              role="alert"
              className="text-xs font-medium text-rose-950 bg-rose-200/75 border border-rose-600/50 rounded-xl p-2.5 leading-relaxed"
            >
              ❌ {aiError}
            </p>
          )}

          {aiWarnings.length > 0 && (
            <div className="text-[11px] font-medium text-amber-950 bg-amber-200/75 border border-amber-600/50 rounded-xl p-2">
              {aiWarnings.map((w, i) => (
                <div key={i}>⚠️ {w}</div>
              ))}
            </div>
          )}

          {isSyncing && (
            <div className="metal-well-3d rounded-xl p-2.5 flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs font-bold text-engraved gap-2">
                <span className="truncate">{syncMessage}</span>
                <span className="font-mono shrink-0">{Math.round(syncProgress * 100)}%</span>
              </div>
              <div className="w-full h-2 bg-slate-400/50 rounded-full overflow-hidden">
                <div
                  className="h-full bg-slate-900 rounded-full transition-all duration-200"
                  style={{ width: `${Math.max(4, Math.round(syncProgress * 100))}%` }}
                />
              </div>
            </div>
          )}

          <button
            type="button"
            disabled={isSyncing}
            onClick={() => void handleRunAiSubtitleSync()}
            className="w-full py-2.5 px-4 rounded-xl metal-btn-active text-sm font-bold inline-flex items-center justify-center gap-2 disabled:opacity-50 transition-all"
          >
            <Wand2 className="w-4 h-4" />
            <span>
              {isSyncing
                ? 'กำลังแยกเสียงร้อง & ซิงค์ซับไตเติล...'
                : 'เริ่มซิงค์และสร้างซับไตเติล AI (.SRT / ฝังซับ)'}
            </span>
          </button>
        </div>
      )}

      {/* ==================== TAB 2: INTERACTIVE CUE EDITOR & SRT/VTT EXPORT ==================== */}
      {subTab === 'cue_editor' && (
        <div className="flex flex-col gap-2.5 min-h-0">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={primarySubCues.length === 0 || cueIssues.length > 0}
                onClick={() =>
                  downloadTextAsFile(srtCode, `${activeMediaStem}.srt`, 'application/x-subrip')
                }
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl metal-btn-active text-xs font-bold disabled:opacity-45"
              >
                <Download className="w-3.5 h-3.5" />
                <span>ดาวน์โหลด .SRT</span>
              </button>
              <button
                type="button"
                disabled={primarySubCues.length === 0 || cueIssues.length > 0}
                onClick={() => downloadTextAsFile(vttCode, `${activeMediaStem}.vtt`, 'text/vtt')}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl metal-btn-active text-xs font-bold disabled:opacity-45"
              >
                <Download className="w-3.5 h-3.5" />
                <span>ดาวน์โหลด .VTT</span>
              </button>
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => subPrimaryInputRef.current?.click()}
                className="px-2.5 py-1.5 rounded-xl metal-btn-3d text-[11px] font-semibold inline-flex items-center gap-1"
              >
                <Upload className="w-3 h-3" />
                <span>นำเข้าซับ</span>
              </button>
              <button
                type="button"
                onClick={onOpenGoogleDrive}
                className="px-2 py-1.5 rounded-xl metal-btn-3d text-[11px] font-semibold inline-flex items-center gap-1"
              >
                <HardDrive className="w-3 h-3" />
                <span>Drive</span>
              </button>
            </div>
          </div>

          {cueIssues.length > 0 && (
            <p className="text-[11px] font-semibold text-rose-950 bg-rose-200/80 border border-rose-600/50 rounded-xl p-2">
              ⚠️ {cueIssues[0]}
            </p>
          )}

          <div className="flex items-center justify-between gap-1 flex-wrap">
            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={primarySubCues.length === 0}
                onClick={() => nudgeAllTimings(-100)}
                className="px-2 py-1 rounded-lg metal-btn-3d text-[10.5px] font-semibold disabled:opacity-45"
              >
                ⏪ -100ms
              </button>
              <button
                type="button"
                disabled={primarySubCues.length === 0}
                onClick={() => nudgeAllTimings(100)}
                className="px-2 py-1 rounded-lg metal-btn-3d text-[10.5px] font-semibold disabled:opacity-45"
              >
                ⏩ +100ms
              </button>
              <button
                type="button"
                onClick={addCueAtPlayhead}
                className="px-2 py-1 rounded-lg metal-btn-3d text-[10.5px] font-semibold inline-flex items-center gap-1"
              >
                <Plus className="w-3 h-3" />
                <span>เพิ่มท่อน ({formatTime(songPlayheadSec)})</span>
              </button>
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setShowRawCodeMode((m) => (m === 'srt' ? 'none' : 'srt'))}
                className={`px-2 py-1 rounded-lg text-[10.5px] font-mono font-bold ${
                  showRawCodeMode === 'srt' ? 'metal-btn-active' : 'metal-btn-3d'
                }`}
              >
                ดูโค้ด .SRT
              </button>
              <button
                type="button"
                onClick={() => setShowRawCodeMode((m) => (m === 'vtt' ? 'none' : 'vtt'))}
                className={`px-2 py-1 rounded-lg text-[10.5px] font-mono font-bold ${
                  showRawCodeMode === 'vtt' ? 'metal-btn-active' : 'metal-btn-3d'
                }`}
              >
                ดูโค้ด .VTT
              </button>
            </div>
          </div>

          {showRawCodeMode !== 'none' && (
            <div className="flex flex-col gap-1">
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() =>
                    void navigator.clipboard.writeText(
                      showRawCodeMode === 'srt' ? srtCode : vttCode
                    )
                  }
                  className="px-2 py-0.5 rounded-lg metal-btn-3d text-[10.5px] font-semibold"
                >
                  📋 คัดลอกโค้ด .{showRawCodeMode.toUpperCase()}
                </button>
              </div>
              <pre className="max-h-44 overflow-auto rounded-xl bg-slate-950 text-slate-100 p-2.5 text-[11px] font-mono whitespace-pre-wrap">
                {(showRawCodeMode === 'srt' ? srtCode : vttCode) || '(ยังไม่มีข้อมูล)'}
              </pre>
            </div>
          )}

          {primarySubCues.length === 0 ? (
            <div className="metal-well-3d rounded-xl p-5 text-center text-xs text-engraved-sub">
              ยังไม่มีท่อนซับไตเติล — กดแท็บ <strong>🤖 1. ซิงค์ซับ AI</strong> เพื่อสร้างอัตโนมัติ
              หรือกดปุ่ม <strong>นำเข้าซับ</strong> ด้านบน
            </div>
          ) : (
            <div className="flex flex-col gap-1.5 max-h-[380px] overflow-y-auto pr-1">
              {primarySubCues.map((cue, idx) => {
                const activeNow =
                  songPlayheadSec >= cue.startSec && songPlayheadSec <= cue.endSec;
                return (
                  <div
                    key={idx}
                    className={`rounded-xl p-2 flex flex-col gap-1.5 border transition-all ${
                      activeNow
                        ? 'bg-white/90 border-slate-900 shadow-sm'
                        : 'metal-well-3d border-slate-500/35'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <div className="flex items-center gap-1 font-mono text-[11px]">
                        <span className="font-bold text-engraved w-6">#{idx + 1}</span>
                        <input
                          type="number"
                          step="0.05"
                          min="0"
                          value={cue.startSec}
                          onChange={(e) => {
                            const val = parseFloat(e.target.value);
                            if (Number.isFinite(val) && val >= 0) {
                              updateSingleCue(idx, { startSec: val });
                            }
                          }}
                          className="w-16 px-1.5 py-0.5 rounded bg-white/85 border border-slate-500/40 text-right font-semibold"
                        />
                        <span>→</span>
                        <input
                          type="number"
                          step="0.05"
                          min="0"
                          value={cue.endSec}
                          onChange={(e) => {
                            const val = parseFloat(e.target.value);
                            if (Number.isFinite(val) && val >= 0) {
                              updateSingleCue(idx, { endSec: val });
                            }
                          }}
                          className="w-16 px-1.5 py-0.5 rounded bg-white/85 border border-slate-500/40 text-right font-semibold"
                        />
                        <span className="text-[10px] text-engraved-sub">
                          ({(cue.endSec - cue.startSec).toFixed(1)}s)
                        </span>
                      </div>

                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => onSeek(Math.max(0, cue.startSec - startTime))}
                          title="กระโดดไปฟังท่อนนี้"
                          className="p-1 rounded-lg metal-btn-3d"
                        >
                          <Play className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => removeCueAt(idx)}
                          title="ลบท่อนนี้"
                          className="p-1 rounded-lg metal-btn-3d text-rose-900"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </div>

                    <textarea
                      rows={cue.text.includes('\n') ? 2 : 1}
                      value={cue.text}
                      onChange={(e) => updateSingleCue(idx, { text: e.target.value })}
                      className="w-full px-2 py-1 rounded-lg bg-white/90 border border-slate-500/40 text-xs text-slate-950 font-medium resize-y"
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* ==================== TAB 3: BURN-IN VISUAL STYLING & MP4 EXPORT ==================== */}
      {subTab === 'burnin_style' && (
        <div className="flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold text-engraved flex items-center gap-1.5">
              <Subtitles className="w-3.5 h-3.5" />
              <span>การแสดงซับไตเติลฝังลงบนจอวิดีโอ MV</span>
            </span>
            <button
              type="button"
              onClick={() => updateBurnin({ enabled: !subtitleConfig.enabled })}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-bold ${
                subtitleConfig.enabled ? 'metal-btn-active' : 'metal-btn-3d'
              }`}
            >
              {subtitleConfig.enabled ? '✓ เปิดฝังซับอยู่' : 'ปิดฝังซับไว้'}
            </button>
          </div>

          {/* Single Thai vs Dual EN+TH */}
          <div className="grid grid-cols-2 p-1 metal-well-3d rounded-xl gap-1">
            {(
              [
                { key: 'thai_single', label: '🇹🇭 เพลงไทย / แทร็กเดียว' },
                { key: 'intl_dual', label: '🌍 สากล + แปลไทย (2 ไฟล์)' },
              ] as Array<{ key: SubtitleMode; label: string }>
            ).map((m) => (
              <button
                key={m.key}
                type="button"
                onClick={() => updateBurnin({ mode: m.key })}
                className={`py-1.5 px-2 rounded-lg text-[11px] font-semibold truncate ${
                  subtitleConfig.mode === m.key
                    ? 'metal-btn-active'
                    : 'text-engraved-sub hover:text-engraved'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {/* External Primary / Secondary Subtitle File Slots */}
          <div className="flex flex-col gap-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => subPrimaryInputRef.current?.click()}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl metal-btn-3d text-[11px] font-semibold"
              >
                <Upload className="w-3 h-3" />
                <span>
                  {subtitleConfig.mode === 'intl_dual'
                    ? '1. เลือกซับหลักด้านบน (.srt/.vtt)'
                    : 'อัปโหลดไฟล์ซับหลัก (.srt/.vtt/.lrc/.ass)'}
                </span>
              </button>
              {primarySubCues.length > 0 && (
                <button
                  type="button"
                  onClick={() => onClearSubtitle('primary')}
                  className="px-2 py-1.5 rounded-xl metal-btn-3d text-[11px] font-semibold text-rose-900 inline-flex items-center gap-1"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>ล้างซับหลัก ({primarySubCues.length})</span>
                </button>
              )}
            </div>

            {subtitleConfig.mode === 'intl_dual' && (
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => subSecondaryInputRef.current?.click()}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl metal-btn-3d border border-amber-700/50 text-[11px] font-semibold"
                >
                  <Upload className="w-3 h-3" />
                  <span>
                    {secondarySubName
                      ? `เปลี่ยนคำแปลล่าง (${secondarySubCues.length} ท่อน)`
                      : '2. เลือกไฟล์ซับคำแปลไทยด้านล่าง'}
                  </span>
                </button>
                {secondarySubCues.length > 0 && (
                  <button
                    type="button"
                    onClick={() => onClearSubtitle('secondary')}
                    className="px-2 py-1.5 rounded-xl metal-btn-3d text-[11px] text-rose-900"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                )}
              </div>
            )}
          </div>

          {subtitleError && (
            <p className="text-[11px] font-medium text-rose-900">{subtitleError}</p>
          )}

          {/* Burn-in Visual Style Controls */}
          <div className="metal-well-3d rounded-xl p-2.5 flex flex-col gap-2">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-1">
              {SUBTITLE_PRESETS.map((p) => (
                <button
                  key={p.key}
                  type="button"
                  title={p.description}
                  onClick={() => updateBurnin(p.patch)}
                  className={`px-1.5 py-1 rounded-lg text-[10.5px] font-semibold truncate ${
                    subtitleConfig.preset === p.key ? 'metal-btn-active' : 'metal-btn-3d'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <div className="grid grid-cols-3 gap-1">
                {SUBTITLE_FONT_OPTIONS.map((f) => (
                  <button
                    key={f.key}
                    type="button"
                    onClick={() => updateBurnin({ fontFamily: f.key as SubtitleFontFamily })}
                    className={`px-1 py-1 rounded-lg text-[10px] font-semibold truncate ${
                      subtitleConfig.fontFamily === f.key ? 'metal-btn-active' : 'metal-btn-3d'
                    }`}
                  >
                    {f.label.replace('Noto Sans ', 'Noto ')}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-4 gap-1">
                {[
                  { label: 'ล่าง', posY: 0.88 },
                  { label: 'เหนือคลื่น', posY: 0.72 },
                  { label: 'กลาง', posY: 0.54 },
                  { label: 'บน', posY: 0.2 },
                ].map((pos) => (
                  <button
                    key={pos.label}
                    type="button"
                    onClick={() => updateBurnin({ posY: pos.posY })}
                    className={`px-1 py-1 rounded-lg text-[10px] font-semibold truncate ${
                      Math.abs(subtitleConfig.posY - pos.posY) < 0.03
                        ? 'metal-btn-active'
                        : 'metal-btn-3d'
                    }`}
                  >
                    {pos.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-x-3 gap-y-1.5">
              <div className="flex flex-col gap-0.5">
                <div className="flex justify-between text-[10px]">
                  <span className="text-engraved-sub font-semibold">ขนาดตัวอักษร</span>
                  <span className="font-mono font-bold">{subtitleConfig.fontSize}px</span>
                </div>
                <input
                  type="range"
                  min={24}
                  max={88}
                  step={2}
                  value={subtitleConfig.fontSize}
                  onChange={(e) => updateBurnin({ fontSize: parseInt(e.target.value, 10) })}
                  className="w-full h-1.5 bg-slate-500/45 rounded-lg appearance-none cursor-pointer accent-slate-900"
                />
              </div>

              <div className="flex flex-col gap-0.5">
                <div className="flex justify-between text-[10px]">
                  <span className="text-engraved-sub font-semibold">ตำแหน่งสูง-ต่ำ</span>
                  <span className="font-mono font-bold">
                    {Math.round(subtitleConfig.posY * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.01}
                  value={subtitleConfig.posY}
                  onChange={(e) => updateBurnin({ posY: parseFloat(e.target.value) })}
                  className="w-full h-1.5 bg-slate-500/45 rounded-lg appearance-none cursor-pointer accent-slate-900"
                />
              </div>

              <div className="flex flex-col gap-0.5">
                <div className="flex justify-between text-[10px]">
                  <span className="text-engraved-sub font-semibold">กล่องพื้นหลัง</span>
                  <span className="font-mono font-bold">
                    {Math.round(subtitleConfig.boxOpacity * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.85}
                  step={0.05}
                  value={subtitleConfig.boxOpacity}
                  onChange={(e) => updateBurnin({ boxOpacity: parseFloat(e.target.value) })}
                  className="w-full h-1.5 bg-slate-500/45 rounded-lg appearance-none cursor-pointer accent-slate-900"
                />
              </div>

              <div className="flex flex-col gap-0.5">
                <div className="flex justify-between text-[10px]">
                  <span className="text-engraved-sub font-semibold">ชดเชยเวลา</span>
                  <span className="font-mono font-bold">
                    {subtitleConfig.timeOffsetSec >= 0 ? '+' : ''}
                    {subtitleConfig.timeOffsetSec.toFixed(1)}s
                  </span>
                </div>
                <input
                  type="range"
                  min={-5}
                  max={5}
                  step={0.1}
                  value={subtitleConfig.timeOffsetSec}
                  onChange={(e) => updateBurnin({ timeOffsetSec: parseFloat(e.target.value) })}
                  className="w-full h-1.5 bg-slate-500/45 rounded-lg appearance-none cursor-pointer accent-slate-900"
                />
              </div>

              <div className="flex items-center gap-2 pt-1 col-span-2">
                <label className="flex items-center gap-1 text-[10.5px] font-semibold text-engraved-sub">
                  <span>สีซับหลัก</span>
                  <input
                    type="color"
                    value={subtitleConfig.primaryColor}
                    onChange={(e) => updateBurnin({ primaryColor: e.target.value })}
                    className="w-6 h-5 rounded cursor-pointer border border-slate-600/50 bg-transparent"
                  />
                </label>
                {subtitleConfig.mode === 'intl_dual' && (
                  <label className="flex items-center gap-1 text-[10.5px] font-semibold text-engraved-sub">
                    <span>สีคำแปล</span>
                    <input
                      type="color"
                      value={subtitleConfig.secondaryColor}
                      onChange={(e) => updateBurnin({ secondaryColor: e.target.value })}
                      className="w-6 h-5 rounded cursor-pointer border border-slate-600/50 bg-transparent"
                    />
                  </label>
                )}
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={onOpenRenderModal}
            className="w-full py-2.5 px-4 rounded-xl metal-btn-active text-sm font-bold inline-flex items-center justify-center gap-2"
          >
            <Film className="w-4 h-4" />
            <span>เรนเดอร์ส่งออกวิดีโอ .MP4 (พร้อมฝังซับไตเติลชุดนี้)</span>
          </button>
        </div>
      )}

      {/* Hidden subtitle file inputs */}
      <input
        ref={subPrimaryInputRef}
        type="file"
        accept={SUPPORTED_SUBTITLE_EXTENSIONS.join(',')}
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void onUploadSubtitleFile(f, 'primary');
          e.target.value = '';
        }}
      />
      <input
        ref={subSecondaryInputRef}
        type="file"
        accept={SUPPORTED_SUBTITLE_EXTENSIONS.join(',')}
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void onUploadSubtitleFile(f, 'secondary');
          e.target.value = '';
        }}
      />

      {/* Footer Quick Handoff Bar */}
      <div className="mt-auto pt-2 border-t border-slate-500/35 flex items-center justify-between gap-2 text-[11px]">
        <span className="text-engraved-sub font-medium flex items-center gap-1 truncate">
          <Sparkles className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">
            {primarySubCues.length > 0
              ? `พร้อมส่งออก: ${primarySubCues.length} ท่อนซับ (.SRT / .VTT / ฝังลง .MP4)`
              : 'ซิงค์ซับ AI เสร็จแล้วพรีวิวบนจอซ้ายได้ทันที'}
          </span>
        </span>
        {primarySubCues.length > 0 && subTab !== 'cue_editor' && (
          <button
            type="button"
            disabled={cueIssues.length > 0}
            title={
              cueIssues.length > 0
                ? `กรุณาแก้ไขเวลาซับที่ซ้อนทับก่อนส่งออก: ${cueIssues[0]}`
                : 'ดาวน์โหลดไฟล์ .SRT'
            }
            onClick={() =>
              downloadTextAsFile(srtCode, `${activeMediaStem}.srt`, 'application/x-subrip')
            }
            className="px-2.5 py-1 rounded-lg metal-btn-3d font-bold shrink-0 disabled:opacity-45"
          >
            ⬇️ .SRT
          </button>
        )}
      </div>
    </aside>
  );
};
