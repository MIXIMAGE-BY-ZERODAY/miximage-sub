export type SubtitleMode = 'thai_single' | 'intl_dual';
export type SubtitlePresetKey =
  | 'cinema_clean'
  | 'warm_translation'
  | 'glass_pill'
  | 'soft_neon';
export type SubtitleFontFamily = 'Noto Sans Thai' | 'Prompt' | 'Kanit';

export const SUPPORTED_SUBTITLE_EXTENSIONS = [
  '.srt',
  '.sbv',
  '.vtt',
  '.lrc',
  '.ass',
  '.ssa',
  '.txt',
] as const;

export interface SubtitleCue {
  startSec: number;
  endSec: number;
  text: string;
}

export interface SubtitleConfig {
  enabled: boolean;
  mode: SubtitleMode;
  preset: SubtitlePresetKey;
  fontFamily: SubtitleFontFamily;
  posY: number; // normalized 0.08 .. 0.95 (0.86 = lower MV safe area)
  fontSize: number; // base px at 1080p height (24 .. 88)
  secondaryScale: number; // 0.50 .. 0.90 (Thai translation ratio under English)
  primaryColor: string; // hex #RRGGBB
  secondaryColor: string; // hex #RRGGBB
  outlineWidth: number; // 0 .. 8 px at 1080p
  boxOpacity: number; // 0 .. 0.85 backdrop pill opacity
  timeOffsetSec: number; // -5.0 .. +5.0 s
  fadeMs: number; // 0 .. 400 ms
}

export interface SubtitlePresetSpec {
  key: SubtitlePresetKey;
  label: string;
  description: string;
  patch: Partial<SubtitleConfig>;
}

export const SUBTITLE_PRESETS: SubtitlePresetSpec[] = [
  {
    key: 'cinema_clean',
    label: 'Cinema Clean',
    description: 'ตัวขาวคมขอบดำบาง + เงาฟุ้งนุ่ม ไร้กล่องพื้นหลัง',
    patch: {
      preset: 'cinema_clean',
      primaryColor: '#FFFFFF',
      secondaryColor: '#E2E8F0',
      outlineWidth: 4,
      boxOpacity: 0,
      fadeMs: 180,
    },
  },
  {
    key: 'warm_translation',
    label: 'Warm Translation',
    description: 'อังกฤษขาวเด่น + คำแปลไทยสีทองครีมอบอุ่นแยกสายตาง่าย',
    patch: {
      preset: 'warm_translation',
      primaryColor: '#FFFFFF',
      secondaryColor: '#FDE68A',
      outlineWidth: 4.5,
      boxOpacity: 0.18,
      fadeMs: 180,
    },
  },
  {
    key: 'glass_pill',
    label: 'Glass Pill',
    description: 'แถบกระจกดำโปร่งแสงมุมมน อ่านชัดแม้ภาพพื้นหลังสว่าง',
    patch: {
      preset: 'glass_pill',
      primaryColor: '#FFFFFF',
      secondaryColor: '#BAE6FD',
      outlineWidth: 1.5,
      boxOpacity: 0.58,
      fadeMs: 160,
    },
  },
  {
    key: 'soft_neon',
    label: 'Soft Neon',
    description: 'ตัวอักษรเรืองแสงอ่อนๆ ละมุนเข้ากับคลื่นเสียงนีออน',
    patch: {
      preset: 'soft_neon',
      primaryColor: '#F8FAFC',
      secondaryColor: '#A5F3FC',
      outlineWidth: 3,
      boxOpacity: 0,
      fadeMs: 220,
    },
  },
];

export const SUBTITLE_FONT_OPTIONS: Array<{
  key: SubtitleFontFamily;
  label: string;
}> = [
  { key: 'Noto Sans Thai', label: 'Noto Sans Thai' },
  { key: 'Prompt', label: 'Prompt' },
  { key: 'Kanit', label: 'Kanit' },
];

export function getDefaultSubtitleConfig(): SubtitleConfig {
  return {
    enabled: false,
    mode: 'thai_single',
    preset: 'warm_translation',
    fontFamily: 'Noto Sans Thai',
    posY: 0.86,
    fontSize: 46,
    secondaryScale: 0.7,
    primaryColor: '#FFFFFF',
    secondaryColor: '#FDE68A',
    outlineWidth: 4,
    boxOpacity: 0.18,
    timeOffsetSec: 0,
    fadeMs: 180,
  };
}

export function clampSubtitleConfig(cfg: SubtitleConfig): SubtitleConfig {
  const mode: SubtitleMode = cfg.mode === 'intl_dual' ? 'intl_dual' : 'thai_single';
  const preset: SubtitlePresetKey =
    cfg.preset === 'cinema_clean' ||
    cfg.preset === 'glass_pill' ||
    cfg.preset === 'soft_neon'
      ? cfg.preset
      : 'warm_translation';
  const fontFamily: SubtitleFontFamily =
    cfg.fontFamily === 'Prompt' || cfg.fontFamily === 'Kanit'
      ? cfg.fontFamily
      : 'Noto Sans Thai';
  const safeHex = (raw: string | undefined, fallback: string) => {
    const trimmed = (raw || '').trim();
    return /^#[0-9a-fA-F]{6}$/.test(trimmed) ? trimmed.toUpperCase() : fallback;
  };
  return {
    enabled: Boolean(cfg.enabled),
    mode,
    preset,
    fontFamily,
    posY: Math.min(0.95, Math.max(0.08, Number((cfg.posY ?? 0.86).toFixed(3)))),
    fontSize: Math.min(88, Math.max(24, Math.round(cfg.fontSize ?? 46))),
    secondaryScale: Math.min(
      0.9,
      Math.max(0.5, Number((cfg.secondaryScale ?? 0.7).toFixed(2)))
    ),
    primaryColor: safeHex(cfg.primaryColor, '#FFFFFF'),
    secondaryColor: safeHex(cfg.secondaryColor, '#FDE68A'),
    outlineWidth: Math.min(8, Math.max(0, Number((cfg.outlineWidth ?? 4).toFixed(1)))),
    boxOpacity: Math.min(0.85, Math.max(0, Number((cfg.boxOpacity ?? 0.18).toFixed(2)))),
    timeOffsetSec: Math.min(
      5,
      Math.max(-5, Number((cfg.timeOffsetSec ?? 0).toFixed(2)))
    ),
    fadeMs: Math.min(400, Math.max(0, Math.round(cfg.fadeMs ?? 180))),
  };
}

export function isSubtitleFile(file: File | { name: string; type?: string }): boolean {
  const lower = (file.name || '').toLowerCase();
  return SUPPORTED_SUBTITLE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

/**
 * Decodes subtitle bytes cleanly as UTF-8 (stripping BOM), falling back to Windows-874 (Thai)
 * when legacy non-UTF-8 Thai `.srt` files contain invalid UTF-8 sequences.
 */
export function decodeSubtitleBuffer(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  // UTF-16 LE / BE BOM detection
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
    return new TextDecoder('utf-16le').decode(bytes.subarray(2));
  }
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
    return new TextDecoder('utf-16be').decode(bytes.subarray(2));
  }

  try {
    const strictUtf8 = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
    return strictUtf8.replace(/^\uFEFF/, '');
  } catch {
    try {
      return new TextDecoder('windows-874').decode(bytes).replace(/^\uFEFF/, '');
    } catch {
      return new TextDecoder('utf-8').decode(bytes).replace(/^\uFEFF/, '');
    }
  }
}

function parseTimestampSec(raw: string): number {
  const clean = raw.trim().replace(',', '.');
  const parts = clean.split(':');
  if (parts.length === 3) {
    const h = Number(parts[0]);
    const m = Number(parts[1]);
    const s = Number(parts[2]);
    if (Number.isFinite(h) && Number.isFinite(m) && Number.isFinite(s)) {
      return h * 3600 + m * 60 + s;
    }
  } else if (parts.length === 2) {
    const m = Number(parts[0]);
    const s = Number(parts[1]);
    if (Number.isFinite(m) && Number.isFinite(s)) {
      return m * 60 + s;
    }
  }
  return NaN;
}

function cleanCueText(raw: string): string {
  return raw
    .replace(/\r/g, '')
    .replace(/\[br\]/gi, '\n')
    .replace(/\\N/g, '\n')
    .replace(/\\n/g, '\n')
    .replace(/\{[^}]*\}/g, '') // ASS/SSA override tags
    .replace(/<\/?(?:b|i|u|font|c|ruby|rt|v)[^>]*>/gi, '') // HTML/WebVTT tags
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .join('\n')
    .trim();
}

function finalizeCues(cues: SubtitleCue[]): SubtitleCue[] {
  return cues
    .filter(
      (c) =>
        Number.isFinite(c.startSec) &&
        Number.isFinite(c.endSec) &&
        c.endSec > c.startSec &&
        c.text.length > 0
    )
    .sort((a, b) => a.startSec - b.startSec || a.endSec - b.endSec);
}

function parseSrtOrVtt(content: string): SubtitleCue[] {
  const normalized = content.replace(/\r\n?/g, '\n').replace(/^WEBVTT[^\n]*\n/i, '');
  const blocks = normalized.split(/\n{2,}/);
  const cues: SubtitleCue[] = [];
  const timeRe =
    /(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})/;

  for (const block of blocks) {
    const lines = block
      .split('\n')
      .map((l) => l.trimEnd())
      .filter((l) => l.trim().length > 0);
    if (lines.length < 2) continue;

    let timeLineIdx = -1;
    let match: RegExpMatchArray | null = null;
    for (let i = 0; i < Math.min(3, lines.length); i++) {
      const m = lines[i].match(timeRe);
      if (m) {
        timeLineIdx = i;
        match = m;
        break;
      }
    }
    if (timeLineIdx < 0 || !match) continue;

    const startSec = parseTimestampSec(match[1]);
    const endSec = parseTimestampSec(match[2]);
    const text = cleanCueText(lines.slice(timeLineIdx + 1).join('\n'));
    if (text) {
      cues.push({ startSec, endSec, text });
    }
  }
  return finalizeCues(cues);
}

function parseSbv(content: string): SubtitleCue[] {
  const normalized = content.replace(/\r\n?/g, '\n');
  const blocks = normalized.split(/\n{2,}/);
  const cues: SubtitleCue[] = [];
  const timeRe =
    /^(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3})\s*,\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3})$/;

  for (const block of blocks) {
    const lines = block
      .split('\n')
      .map((l) => l.trimEnd())
      .filter((l) => l.trim().length > 0);
    if (lines.length < 2) continue;
    const m = lines[0].trim().match(timeRe);
    if (!m) continue;
    const startSec = parseTimestampSec(m[1]);
    const endSec = parseTimestampSec(m[2]);
    const text = cleanCueText(lines.slice(1).join('\n'));
    if (text) {
      cues.push({ startSec, endSec, text });
    }
  }
  return finalizeCues(cues);
}

function parseLrc(content: string): SubtitleCue[] {
  const lines = content.replace(/\r\n?/g, '\n').split('\n');
  const entries: Array<{ startSec: number; text: string }> = [];
  const tagRe = /\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]/g;

  for (const rawLine of lines) {
    const timestamps: number[] = [];
    let match: RegExpExecArray | null;
    tagRe.lastIndex = 0;
    while ((match = tagRe.exec(rawLine)) !== null) {
      const m = Number(match[1]);
      const s = Number(match[2]);
      const fracRaw = match[3] || '0';
      const frac =
        fracRaw.length === 3
          ? Number(fracRaw) / 1000
          : fracRaw.length === 2
            ? Number(fracRaw) / 100
            : Number(fracRaw) / 10;
      if (Number.isFinite(m) && Number.isFinite(s) && Number.isFinite(frac)) {
        timestamps.push(m * 60 + s + frac);
      }
    }
    if (timestamps.length === 0) continue;
    const text = cleanCueText(rawLine.replace(tagRe, ''));
    for (const ts of timestamps) {
      entries.push({ startSec: ts, text });
    }
  }

  entries.sort((a, b) => a.startSec - b.startSec);
  const cues: SubtitleCue[] = [];
  for (let i = 0; i < entries.length; i++) {
    const cur = entries[i];
    if (!cur.text) continue;
    const nextStart = entries[i + 1]?.startSec;
    const endSec =
      nextStart !== undefined && nextStart > cur.startSec
        ? Math.min(nextStart, cur.startSec + 8.0)
        : cur.startSec + 4.0;
    cues.push({ startSec: cur.startSec, endSec, text: cur.text });
  }
  return finalizeCues(cues);
}

function parseAssOrSsa(content: string): SubtitleCue[] {
  const lines = content.replace(/\r\n?/g, '\n').split('\n');
  const cues: SubtitleCue[] = [];
  let startIdx = 1;
  let endIdx = 2;
  let textIdx = 9;
  let inEvents = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (/^\[Events\]$/i.test(trimmed)) {
      inEvents = true;
      continue;
    }
    if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
      inEvents = false;
      continue;
    }
    if (!inEvents) continue;

    if (/^Format:/i.test(trimmed)) {
      const cols = trimmed
        .slice(7)
        .split(',')
        .map((c) => c.trim().toLowerCase());
      const si = cols.indexOf('start');
      const ei = cols.indexOf('end');
      const ti = cols.indexOf('text');
      if (si >= 0) startIdx = si;
      if (ei >= 0) endIdx = ei;
      if (ti >= 0) textIdx = ti;
      continue;
    }

    if (/^Dialogue:/i.test(trimmed)) {
      const body = trimmed.slice(9).trim();
      const parts = body.split(',');
      if (parts.length <= textIdx) continue;
      const startSec = parseTimestampSec(parts[startIdx]);
      const endSec = parseTimestampSec(parts[endIdx]);
      const rawText = parts.slice(textIdx).join(',');
      const text = cleanCueText(rawText);
      if (text) {
        cues.push({ startSec, endSec, text });
      }
    }
  }
  return finalizeCues(cues);
}

function parseSimpleTimestampTxt(content: string): SubtitleCue[] {
  const lines = content.replace(/\r\n?/g, '\n').split('\n');
  const entries: Array<{ startSec: number; text: string }> = [];
  const lineRe = /^(\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?)\s+(.+)$/;

  for (const line of lines) {
    const m = line.trim().match(lineRe);
    if (!m) continue;
    const startSec = parseTimestampSec(m[1]);
    const text = cleanCueText(m[2]);
    if (Number.isFinite(startSec) && text) {
      entries.push({ startSec, text });
    }
  }
  entries.sort((a, b) => a.startSec - b.startSec);
  const cues: SubtitleCue[] = [];
  for (let i = 0; i < entries.length; i++) {
    const cur = entries[i];
    const nextStart = entries[i + 1]?.startSec;
    const endSec =
      nextStart !== undefined && nextStart > cur.startSec
        ? Math.min(nextStart, cur.startSec + 8.0)
        : cur.startSec + 4.0;
    cues.push({ startSec: cur.startSec, endSec, text: cur.text });
  }
  return finalizeCues(cues);
}

/**
 * Parses `.srt`, `.sbv`, `.vtt`, `.lrc`, `.ass`/`.ssa`, and timestamped `.txt` subtitles
 * automatically based on filename extension and content signatures.
 */
export function parseSubtitleContent(rawContent: string, fileName = ''): SubtitleCue[] {
  const content = rawContent.replace(/^\uFEFF/, '');
  const lower = fileName.toLowerCase();

  if (lower.endsWith('.sbv')) {
    const sbv = parseSbv(content);
    if (sbv.length > 0) return sbv;
  }
  if (lower.endsWith('.lrc')) {
    const lrc = parseLrc(content);
    if (lrc.length > 0) return lrc;
  }
  if (lower.endsWith('.ass') || lower.endsWith('.ssa')) {
    const ass = parseAssOrSsa(content);
    if (ass.length > 0) return ass;
  }
  if (lower.endsWith('.srt') || lower.endsWith('.vtt')) {
    const srt = parseSrtOrVtt(content);
    if (srt.length > 0) return srt;
  }

  // Content-based auto-detection fallback (handles mismatched extensions or raw paste)
  if (/-->/.test(content)) {
    const srt = parseSrtOrVtt(content);
    if (srt.length > 0) return srt;
  }
  if (/^\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}\s*,\s*\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}/m.test(content)) {
    const sbv = parseSbv(content);
    if (sbv.length > 0) return sbv;
  }
  if (/^\[Events\]/im.test(content) || /^Dialogue:/im.test(content)) {
    const ass = parseAssOrSsa(content);
    if (ass.length > 0) return ass;
  }
  if (/\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\]/.test(content)) {
    const lrc = parseLrc(content);
    if (lrc.length > 0) return lrc;
  }
  return parseSimpleTimestampTxt(content);
}

export async function parseSubtitleFile(file: File): Promise<SubtitleCue[]> {
  const buf = await file.arrayBuffer();
  const text = decodeSubtitleBuffer(buf);
  return parseSubtitleContent(text, file.name);
}

export interface ActiveSubtitleSample {
  primaryText: string | null;
  primaryAlpha: number;
  secondaryText: string | null;
  secondaryAlpha: number;
}

function sampleSingleTrack(
  cues: ReadonlyArray<SubtitleCue>,
  tSec: number,
  fadeSec: number
): { text: string | null; alpha: number } {
  if (!cues || cues.length === 0) return { text: null, alpha: 0 };

  const activeTexts: string[] = [];
  let bestAlpha = 0;

  for (let i = 0; i < cues.length; i++) {
    const c = cues[i];
    if (c.startSec > tSec) break;
    if (tSec >= c.startSec && tSec <= c.endSec) {
      activeTexts.push(c.text);
      let a = 1;
      if (fadeSec > 0.001) {
        const halfDur = Math.max(0.01, (c.endSec - c.startSec) * 0.45);
        const effFade = Math.min(fadeSec, halfDur);
        const inA = Math.min(1, (tSec - c.startSec) / effFade);
        const outA = Math.min(1, (c.endSec - tSec) / effFade);
        a = Math.max(0, Math.min(inA, outA));
      }
      if (a > bestAlpha) bestAlpha = a;
    }
  }

  if (activeTexts.length === 0) return { text: null, alpha: 0 };
  return { text: activeTexts.join('\n'), alpha: bestAlpha };
}

/**
 * Samples active primary (Thai or English) and optional secondary (Thai translation) subtitle text
 * at exact `songTimeSec`, applying `timeOffsetSec` and smooth fade-in/out alpha.
 */
export function sampleActiveSubtitles(
  primaryCues: ReadonlyArray<SubtitleCue>,
  secondaryCues: ReadonlyArray<SubtitleCue>,
  songTimeSec: number,
  config: SubtitleConfig
): ActiveSubtitleSample {
  if (!config.enabled) {
    return { primaryText: null, primaryAlpha: 0, secondaryText: null, secondaryAlpha: 0 };
  }
  const t = songTimeSec - config.timeOffsetSec;
  const fadeSec = Math.max(0, config.fadeMs) / 1000;
  const pri = sampleSingleTrack(primaryCues, t, fadeSec);
  const sec =
    config.mode === 'intl_dual'
      ? sampleSingleTrack(secondaryCues, t, fadeSec)
      : { text: null, alpha: 0 };

  return {
    primaryText: pri.text,
    primaryAlpha: pri.alpha,
    secondaryText: sec.text,
    secondaryAlpha: sec.alpha,
  };
}

function hexToAssColor(hex: string, alpha01 = 1): string {
  const clean = hex.trim().replace(/^#/, '');
  const r = clean.slice(0, 2) || 'FF';
  const g = clean.slice(2, 4) || 'FF';
  const b = clean.slice(4, 6) || 'FF';
  // ASS alpha: 00 = opaque, FF = fully transparent
  const aByte = Math.max(0, Math.min(255, Math.round((1 - alpha01) * 255)))
    .toString(16)
    .padStart(2, '0')
    .toUpperCase();
  return `&H${aByte}${b.toUpperCase()}${g.toUpperCase()}${r.toUpperCase()}`;
}

function formatAssTime(sec: number): string {
  const clamped = Math.max(0, sec);
  const totalCs = Math.round(clamped * 100);
  const cs = totalCs % 100;
  const totalSec = Math.floor(totalCs / 100);
  const s = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const m = totalMin % 60;
  const h = Math.floor(totalMin / 60);
  return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(cs).padStart(2, '0')}`;
}

function escapeAssText(raw: string): string {
  return raw
    .replace(/\\/g, '\\\\')
    .replace(/\{/g, '\\{')
    .replace(/\}/g, '\\}')
    .replace(/\r?\n/g, '\\N');
}

/**
 * Generates an Advanced SubStation Alpha (`.ass`) script for FFmpeg `libass` burn-in on Colab GPU.
 * Uses HarfBuzz shaping for 100% accurate Thai vowels/tone marks, exact Trim Start alignment,
 * and non-overlapping dual-track vertical stacking (English top / smaller Thai translation bottom).
 */
export function buildAssSubtitleScript(params: {
  primaryCues: ReadonlyArray<SubtitleCue>;
  secondaryCues: ReadonlyArray<SubtitleCue>;
  config: SubtitleConfig;
  width: number;
  height: number;
  startTimeSec: number;
  durationSec: number;
}): string | null {
  const { primaryCues, secondaryCues, config, width, height, startTimeSec, durationSec } =
    params;
  if (!config.enabled) return null;

  const isDual = config.mode === 'intl_dual';
  const shiftCues = (list: ReadonlyArray<SubtitleCue>): SubtitleCue[] => {
    const out: SubtitleCue[] = [];
    for (const c of list) {
      const s = c.startSec + config.timeOffsetSec - startTimeSec;
      const e = c.endSec + config.timeOffsetSec - startTimeSec;
      const cs = Math.max(0, s);
      const ce = Math.min(durationSec, e);
      if (ce - cs > 0.03) {
        out.push({ startSec: cs, endSec: ce, text: c.text });
      }
    }
    return out;
  };

  const pList = shiftCues(primaryCues);
  const sList = isDual ? shiftCues(secondaryCues) : [];
  if (pList.length === 0 && sList.length === 0) return null;

  const scaleFactor = Math.min(width, height) / 1080;
  const priFontPx = Math.max(18, Math.round(config.fontSize * scaleFactor));
  const secFontPx = Math.max(
    14,
    Math.round(config.fontSize * config.secondaryScale * scaleFactor)
  );
  const marginH = Math.max(24, Math.round(width * 0.06));
  const baseMarginV = Math.max(18, Math.round((1 - config.posY) * height));
  const hasBox = config.boxOpacity > 0.04;
  const borderStyle = hasBox ? 3 : 1;
  const outlinePx = hasBox
    ? Math.max(8, Math.round(12 * scaleFactor))
    : Math.max(0, Number((config.outlineWidth * scaleFactor).toFixed(1)));
  const outlineCol = hasBox
    ? hexToAssColor('#050810', config.boxOpacity)
    : hexToAssColor('#050810', 0.92);
  const backCol = hasBox
    ? hexToAssColor('#050810', config.boxOpacity)
    : hexToAssColor('#000000', config.preset === 'soft_neon' ? 0.45 : 0.65);
  const shadowPx = hasBox ? 0 : Math.max(1, Math.round(2.5 * scaleFactor));

  const header = [
    '[Script Info]',
    'ScriptType: v4.00+',
    `PlayResX: ${width}`,
    `PlayResY: ${height}`,
    'WrapStyle: 0',
    'ScaledBorderAndShadow: yes',
    '',
    '[V4+ Styles]',
    'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
    `Style: Primary,${config.fontFamily},${priFontPx},${hexToAssColor(config.primaryColor, 1)},${hexToAssColor(config.primaryColor, 1)},${outlineCol},${backCol},1,0,0,0,100,100,0,0,${borderStyle},${outlinePx},${shadowPx},2,${marginH},${marginH},${baseMarginV},1`,
    `Style: Secondary,${config.fontFamily},${secFontPx},${hexToAssColor(config.secondaryColor, 1)},${hexToAssColor(config.secondaryColor, 1)},${outlineCol},${backCol},0,0,0,0,100,100,0,0,${borderStyle},${outlinePx},${shadowPx},2,${marginH},${marginH},${baseMarginV},1`,
    '',
    '[Events]',
    'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
  ];

  // Collect exact non-overlapping time slices so dual English (top) + Thai (bottom) never collide
  const cutsSet = new Set<number>();
  for (const c of pList) {
    cutsSet.add(Number(c.startSec.toFixed(3)));
    cutsSet.add(Number(c.endSec.toFixed(3)));
  }
  for (const c of sList) {
    cutsSet.add(Number(c.startSec.toFixed(3)));
    cutsSet.add(Number(c.endSec.toFixed(3)));
  }
  const cuts = Array.from(cutsSet).sort((a, b) => a - b);

  const fadTag = config.fadeMs > 0 ? `{\\fad(${config.fadeMs},${Math.round(config.fadeMs * 0.85)})}` : '';
  const events: string[] = [];

  for (let i = 0; i < cuts.length - 1; i++) {
    const t0 = cuts[i];
    const t1 = cuts[i + 1];
    if (t1 - t0 < 0.025) continue;
    const mid = (t0 + t1) * 0.5;
    const activeP = pList.filter((c) => mid >= c.startSec && mid <= c.endSec).map((c) => c.text);
    const activeS = sList.filter((c) => mid >= c.startSec && mid <= c.endSec).map((c) => c.text);

    if (activeP.length === 0 && activeS.length === 0) continue;

    const pJoined = activeP.join('\n');
    const sJoined = activeS.join('\n');
    const startStr = formatAssTime(t0);
    const endStr = formatAssTime(t1);

    if (activeS.length > 0 && activeP.length > 0) {
      const secLines = Math.max(1, sJoined.split('\n').length);
      const stackLift = Math.round(secLines * secFontPx * 1.38 + Math.max(10, secFontPx * 0.35));
      const priMarginV = Math.min(height - priFontPx - 12, baseMarginV + stackLift);
      events.push(
        `Dialogue: 0,${startStr},${endStr},Secondary,,0,0,${baseMarginV},,${fadTag}${escapeAssText(sJoined)}`
      );
      events.push(
        `Dialogue: 1,${startStr},${endStr},Primary,,0,0,${priMarginV},,${fadTag}${escapeAssText(pJoined)}`
      );
    } else if (activeP.length > 0) {
      events.push(
        `Dialogue: 1,${startStr},${endStr},Primary,,0,0,${baseMarginV},,${fadTag}${escapeAssText(pJoined)}`
      );
    } else {
      events.push(
        `Dialogue: 0,${startStr},${endStr},Secondary,,0,0,${baseMarginV},,${fadTag}${escapeAssText(sJoined)}`
      );
    }
  }

  return [...header, ...events, ''].join('\n');
}
