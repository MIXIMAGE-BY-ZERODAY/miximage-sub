import type { SubtitleCue } from '../engine/subtitles';

export function sanitizeMediaStem(filename: string): string {
  const dotIdx = filename.lastIndexOf('.');
  const rawStem = (dotIdx > 0 ? filename.slice(0, dotIdx) : filename).trim();
  const cleaned = rawStem
    .replace(/\([^)]*BPM[^)]*\)/gi, '')
    .replace(/\s*\(เสียงจากวิดีโอ\)\s*/g, '')
    .replace(/[<>:"/\\|?*]/g, '_')
    .trim();
  return cleaned || 'miximage_subtitle';
}

export interface ActiveSubtitleMediaInfo {
  stem: string;
  sourceName: string;
  badgeText: string;
}

export function resolveActiveSubtitleMediaInfo(params: {
  directMediaName?: string | null;
  handedOffVideoName?: string | null;
  videoName?: string | null;
  videoAudioMode?: 'mute' | 'extract';
  audioName?: string | null;
  isDemoAudio?: boolean;
}): ActiveSubtitleMediaInfo {
  const {
    directMediaName,
    handedOffVideoName,
    videoName,
    videoAudioMode = 'mute',
    audioName,
    isDemoAudio = false,
  } = params;

  if (directMediaName) {
    return {
      stem: sanitizeMediaStem(directMediaName),
      sourceName: directMediaName,
      badgeText: `📁 ไฟล์ในหน้า 2: ${directMediaName}`,
    };
  }

  if (handedOffVideoName) {
    return {
      stem: sanitizeMediaStem(handedOffVideoName),
      sourceName: handedOffVideoName,
      badgeText: `🎬 รับไฟล์ VDO จากหน้า 1: ${handedOffVideoName}`,
    };
  }

  if (videoName && videoAudioMode === 'extract') {
    return {
      stem: sanitizeMediaStem(videoName),
      sourceName: videoName,
      badgeText: `🎬 เชื่อม VDO จากหน้า 1: ${videoName}`,
    };
  }

  if (!isDemoAudio && audioName) {
    const loopSuffix = videoName ? ` (ภาพลูป: ${videoName})` : '';
    return {
      stem: sanitizeMediaStem(audioName),
      sourceName: audioName,
      badgeText: `🎵 เชื่อมเพลงจากหน้า 1: ${audioName}${loopSuffix}`,
    };
  }

  if (videoName) {
    return {
      stem: sanitizeMediaStem(videoName),
      sourceName: videoName,
      badgeText: `🎬 เชื่อม VDO จากหน้า 1: ${videoName}`,
    };
  }

  return {
    stem: 'miximage_mv_subtitle',
    sourceName: audioName || 'miximage_mv_subtitle.wav',
    badgeText: `🎵 เชื่อมเสียงจากหน้า 1: ${audioName || 'Demo Track'}`,
  };
}

export function formatSrtTimestamp(seconds: number): string {
  const totalMs = Math.max(0, Math.round(seconds * 1000));
  const hours = Math.floor(totalMs / 3_600_000);
  const rem1 = totalMs % 3_600_000;
  const minutes = Math.floor(rem1 / 60_000);
  const rem2 = rem1 % 60_000;
  const secs = Math.floor(rem2 / 1000);
  const millis = rem2 % 1000;
  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')},${String(millis).padStart(3, '0')}`;
}

export function formatVttTimestamp(seconds: number): string {
  return formatSrtTimestamp(seconds).replace(',', '.');
}

export function validateStudioCues(cues: SubtitleCue[]): string[] {
  const issues: string[] = [];
  for (let i = 0; i < cues.length; i += 1) {
    const c = cues[i];
    if (!c.text.trim()) {
      issues.push(`ท่อนที่ #${i + 1} ไม่มีข้อความซับไตเติล`);
    }
    if (c.text.includes('-->')) {
      issues.push(`ท่อนที่ #${i + 1} มีเครื่องหมาย '-->' ที่ไม่อนุญาต`);
    }
    if (!Number.isFinite(c.startSec) || !Number.isFinite(c.endSec) || c.startSec < 0) {
      issues.push(`ท่อนที่ #${i + 1} มีค่าเวลาไม่ถูกต้อง`);
    } else if (Math.round(c.endSec * 1000) <= Math.round(c.startSec * 1000)) {
      issues.push(
        `ท่อนที่ #${i + 1}: เวลาจบ (${c.endSec.toFixed(2)}s) ต้องมากกว่าเวลาเริ่ม (${c.startSec.toFixed(2)}s)`
      );
    }
    if (i > 0) {
      const prevEndMs = Math.round(cues[i - 1].endSec * 1000);
      const currStartMs = Math.round(c.startSec * 1000);
      if (currStartMs < prevEndMs) {
        issues.push(`ท่อนที่ #${i} และ #${i + 1} มีเวลาซ้อนทับกัน`);
      }
    }
  }
  return issues;
}

function shiftCuesForClipExport(
  cues: ReadonlyArray<SubtitleCue>,
  trimStartSec: number
): SubtitleCue[] {
  if (!trimStartSec || trimStartSec <= 0.001) {
    return [...cues];
  }
  const shifted: SubtitleCue[] = [];
  for (const c of cues) {
    if (c.endSec <= trimStartSec + 0.02) continue;
    const s = Math.max(0, Number((c.startSec - trimStartSec).toFixed(3)));
    const e = Math.max(Number((s + 0.08).toFixed(3)), Number((c.endSec - trimStartSec).toFixed(3)));
    shifted.push({ startSec: s, endSec: e, text: c.text });
  }
  return shifted;
}

export function serializeStudioCuesToSrt(
  cues: ReadonlyArray<SubtitleCue>,
  trimStartSec = 0
): string {
  const ready = shiftCuesForClipExport(cues, trimStartSec);
  if (ready.length === 0) return '';
  return (
    ready
      .map((c, idx) => {
        const cleanLines = c.text
          .split(/\r?\n/)
          .map((ln) => ln.trim())
          .filter(Boolean)
          .join('\n');
        return `${idx + 1}\n${formatSrtTimestamp(c.startSec)} --> ${formatSrtTimestamp(c.endSec)}\n${cleanLines}`;
      })
      .join('\n\n') + '\n'
  );
}

export function serializeStudioCuesToVtt(
  cues: ReadonlyArray<SubtitleCue>,
  trimStartSec = 0
): string {
  const ready = shiftCuesForClipExport(cues, trimStartSec);
  if (ready.length === 0) return 'WEBVTT\n';
  const blocks = ready.map((c, idx) => {
    const cleanLines = c.text
      .split(/\r?\n/)
      .map((ln) => ln.trim())
      .filter(Boolean)
      .join('\n');
    return `${idx + 1}\n${formatVttTimestamp(c.startSec)} --> ${formatVttTimestamp(c.endSec)}\n${cleanLines}`;
  });
  return `WEBVTT\n\n${blocks.join('\n\n')}\n`;
}

export function downloadTextAsFile(content: string, filename: string, mimeType: string): void {
  const blob = new Blob([content], { type: `${mimeType};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
