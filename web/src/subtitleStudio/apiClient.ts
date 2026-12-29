import type {
  EndpointCheckResult,
  JobStatusResponse,
  LanguageKey,
  MvTextPresetKey,
  PipelineJobResult,
  ServerHealthInfo,
  WhisperModelName,
} from './types';
import { sanitizeMediaStem } from './subtitleSerializer';

const MAX_TUNNEL_SAFE_BYTES = 84 * 1024 * 1024; // 84 MB (well below Cloudflare Quick Tunnel's 100 MB limit)

export function normalizeEndpointUrl(rawUrl: string): string {
  const raw = (rawUrl || '').trim();
  if (!raw) return '';

  // If user pasted an entire console line containing a trycloudflare or lhr.life URL, extract just the URL
  const cfMatch = raw.match(/https?:\/\/[a-zA-Z0-9-]+\.(?:trycloudflare\.com|lhr\.life)/i);
  if (cfMatch) {
    return cfMatch[0].toLowerCase();
  }
  const bareCfMatch = raw.match(/[a-zA-Z0-9-]+\.(?:trycloudflare\.com|lhr\.life)/i);
  if (bareCfMatch && !/^https?:\/\//i.test(raw)) {
    return `https://${bareCfMatch[0].toLowerCase()}`;
  }

  const trimmed = raw.replace(/\/+$/, '');
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  if (trimmed.includes('ngrok')) {
    return `https://${trimmed}`;
  }
  return `http://${trimmed}`;
}

async function fetchWithTimeout(url: string, timeoutMs: number): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      method: 'GET',
      mode: 'cors',
      cache: 'no-store',
      signal: controller.signal,
    });
  } finally {
    window.clearTimeout(timer);
  }
}

export async function probeSubtitleServerHealth(
  rawBaseUrl: string,
  timeoutMs = 9000
): Promise<EndpointCheckResult> {
  const baseUrl = normalizeEndpointUrl(rawBaseUrl);
  if (!baseUrl) {
    return {
      online: false,
      subtitleReady: false,
      baseUrl: '',
      latencyMs: 0,
      health: null,
      errorTh: 'ยังไม่ได้ระบุลิงก์เซิร์ฟเวอร์',
    };
  }

  const started = performance.now();
  try {
    const resp = await fetchWithTimeout(`${baseUrl}/api/health`, timeoutMs);
    const latencyMs = Math.round(performance.now() - started);

    if (resp.ok) {
      const data = (await resp.json()) as ServerHealthInfo;
      if (data?.status === 'ok') {
        return {
          online: true,
          subtitleReady: true,
          baseUrl,
          latencyMs,
          health: data,
          errorTh: null,
        };
      }
    }

    // Check if user connected an older render-only Colab notebook that lacks /api/health
    if (resp.status === 404) {
      const legacyResp = await fetchWithTimeout(`${baseUrl}/health`, 6000).catch(() => null);
      if (legacyResp && legacyResp.ok) {
        return {
          online: true,
          subtitleReady: false,
          baseUrl,
          latencyMs,
          health: null,
          errorTh:
            'Colab ที่เชื่อมอยู่ยังเป็นรุ่นเก่า (เรนเดอร์ VDO อย่างเดียว ยังไม่มี AI ซิงค์ซับ) — กดปุ่ม "คัดลอกโค้ด Colab ใหม่" หรือ "ดาวน์โหลด .ipynb" ด้านล่างไปรันแทนได้เลย',
        };
      }
    }

    return {
      online: false,
      subtitleReady: false,
      baseUrl,
      latencyMs,
      health: null,
      errorTh: `เซิร์ฟเวอร์ตอบกลับ HTTP ${resp.status}`,
    };
  } catch {
    return {
      online: false,
      subtitleReady: false,
      baseUrl,
      latencyMs: Math.round(performance.now() - started),
      health: null,
      errorTh:
        'ไม่สามารถเชื่อมต่อ Colab Server ได้ (ลิงก์อาจหมดอายุหรือปิดแท็บ Colab ไปแล้ว)',
    };
  }
}

export function encodeMultiChannelPcm16Wav(
  channels: Float32Array[],
  sampleRate: number
): Uint8Array {
  const numChannels = Math.max(1, Math.min(2, channels.length));
  const numFrames = channels[0]?.length ?? 0;
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = numFrames * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, dataSize, true);

  let byteOffset = 44;
  for (let i = 0; i < numFrames; i += 1) {
    for (let c = 0; c < numChannels; c += 1) {
      const s = Math.max(-1, Math.min(1, channels[c][i] ?? 0));
      view.setInt16(byteOffset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      byteOffset += 2;
    }
  }

  return new Uint8Array(buffer);
}

export function buildAudioPayloadForSubtitleSync(params: {
  directMediaFile: File | null;
  sourceAudioFile: File | null;
  isUntrimmedFullSong: boolean;
  audioSamples: Float32Array | null;
  audioBuffer: AudioBuffer | null;
  audioSampleRate: number;
  startTimeSec: number;
  durationSec: number;
  sourceName: string;
}): { file: File; trimOffsetSec: number } {
  const {
    directMediaFile,
    sourceAudioFile,
    isUntrimmedFullSong,
    audioSamples,
    audioBuffer,
    audioSampleRate,
    startTimeSec,
    durationSec,
    sourceName,
  } = params;

  // 1. Direct upload on Page 2 (full file, stereo preserved)
  if (directMediaFile && directMediaFile.size <= MAX_TUNNEL_SAFE_BYTES) {
    return { file: directMediaFile, trimOffsetSec: 0 };
  }

  // 2. Original uploaded MP3/M4A/WAV/MP4 from Page 1 when untrimmed and within 84 MB
  if (
    !directMediaFile &&
    isUntrimmedFullSong &&
    sourceAudioFile &&
    sourceAudioFile.size <= MAX_TUNNEL_SAFE_BYTES
  ) {
    return { file: sourceAudioFile, trimOffsetSec: 0 };
  }

  // Fallback if browser could not decode container into WebAudio buffer (e.g. .mkv/.flac)
  if (!audioBuffer && (!audioSamples || audioSamples.length === 0)) {
    const rawCandidate = directMediaFile || sourceAudioFile;
    if (rawCandidate) {
      return { file: rawCandidate, trimOffsetSec: 0 };
    }
    throw new Error('ไม่พบข้อมูลคลื่นเสียงสำหรับส่งไปซิงค์ซับไตเติล กรุณาเลือกไฟล์เสียงหรือวิดีโอใหม่');
  }

  // 3. Slice decoded buffer (preserving 2-channel stereo for Demucs whenever under 84 MB)
  const effectiveStart = directMediaFile ? 0 : Math.max(0, startTimeSec);
  const srcSr = audioBuffer ? audioBuffer.sampleRate : audioSampleRate;
  const srcLen = audioBuffer ? audioBuffer.length : (audioSamples?.length ?? 0);
  const startIdx = Math.max(0, Math.min(srcLen - 1, Math.round(effectiveStart * srcSr)));
  const rawFrameCount = Math.max(
    1,
    Math.min(srcLen - startIdx, Math.round(durationSec * srcSr))
  );

  const srcChannels = audioBuffer ? Math.min(2, audioBuffer.numberOfChannels) : 1;
  const estStereoBytes = 44 + rawFrameCount * srcChannels * 2;

  // Choose target decimation / channel count so WAV upload never exceeds Cloudflare 100 MB limit
  let step = 1;
  let outChannels = srcChannels;
  if (estStereoBytes > MAX_TUNNEL_SAFE_BYTES) {
    if (estStereoBytes / 2 <= MAX_TUNNEL_SAFE_BYTES && srcSr >= 32000) {
      step = 2; // e.g. 48kHz -> 24kHz stereo
    } else {
      outChannels = 1;
      step = srcSr >= 32000 ? 2 : 1; // 24kHz or 16kHz mono
      while (
        44 + Math.floor(rawFrameCount / step) * outChannels * 2 > MAX_TUNNEL_SAFE_BYTES &&
        srcSr / (step + 1) >= 8000
      ) {
        step += 1;
      }
    }
  }

  const outSr = Math.max(8000, Math.round(srcSr / step));
  const outFrames = Math.max(1, Math.floor(rawFrameCount / step));
  const channelSlices: Float32Array[] = Array.from(
    { length: outChannels },
    () => new Float32Array(outFrames)
  );

  if (audioBuffer && outChannels === 2 && audioBuffer.numberOfChannels >= 2) {
    const ch0 = audioBuffer.getChannelData(0);
    const ch1 = audioBuffer.getChannelData(1);
    for (let i = 0; i < outFrames; i += 1) {
      const idx = startIdx + i * step;
      channelSlices[0][i] = ch0[idx] ?? 0;
      channelSlices[1][i] = ch1[idx] ?? 0;
    }
  } else if (audioBuffer) {
    const chCount = audioBuffer.numberOfChannels;
    const chArrs = Array.from({ length: chCount }, (_, c) => audioBuffer.getChannelData(c));
    for (let i = 0; i < outFrames; i += 1) {
      const idx = startIdx + i * step;
      let sum = 0;
      for (let c = 0; c < chCount; c += 1) sum += chArrs[c][idx] ?? 0;
      channelSlices[0][i] = sum / chCount;
    }
  } else {
    for (let i = 0; i < outFrames; i += 1) {
      const idx = startIdx + i * step;
      channelSlices[0][i] = audioSamples?.[idx] ?? 0;
    }
  }

  const wavBytes = encodeMultiChannelPcm16Wav(channelSlices, outSr);
  const stem = sanitizeMediaStem(directMediaFile?.name || sourceName || 'miximage_song');
  return {
    file: new File([wavBytes.buffer as ArrayBuffer], `${stem}.wav`, { type: 'audio/wav' }),
    trimOffsetSec: effectiveStart,
  };
}

export interface SubmitSubtitleJobParams {
  baseUrl: string;
  mediaFile: File;
  rawLyrics: string;
  cleanedLyrics: string;
  preset: MvTextPresetKey;
  modelName: WhisperModelName;
  language: LanguageKey;
  useVocalSeparation: boolean;
  breathingGapMs: number;
  device?: 'auto' | 'cuda' | 'cpu';
  onProgress: (progress: number, messageTh: string) => void;
}

async function submitAndPollSingleSubtitleJob(
  params: SubmitSubtitleJobParams,
  deviceOverride: 'auto' | 'cuda' | 'cpu'
): Promise<PipelineJobResult> {
  const endpoint = normalizeEndpointUrl(params.baseUrl);
  if (!endpoint) {
    throw new Error('ไม่พบ URL ของเซิร์ฟเวอร์ประมวลผลซับไตเติล');
  }

  const form = new FormData();
  form.append('media_file', params.mediaFile, params.mediaFile.name);
  form.append('raw_lyrics', params.rawLyrics);
  form.append('cleaned_lyrics', params.cleanedLyrics);
  form.append('preset', params.preset);
  form.append('model_name', params.modelName);
  form.append('language', params.language);
  form.append('use_vocal_separation', params.useVocalSeparation ? 'true' : 'false');
  form.append('breathing_gap_ms', String(params.breathingGapMs));
  form.append('max_chars_per_line', '0');
  form.append('device', deviceOverride);

  const sizeMb = (params.mediaFile.size / (1024 * 1024)).toFixed(1);
  params.onProgress(0.03, `กำลังส่งไฟล์เสียง (${sizeMb} MB) ไปยังเซิร์ฟเวอร์ AI ซิงค์ซับ...`);

  let submitResp: Response;
  try {
    submitResp = await fetch(`${endpoint}/api/jobs`, {
      method: 'POST',
      body: form,
    });
  } catch {
    throw new Error(
      'การเชื่อมต่อขาดหายขณะส่งไฟล์ กรุณาตรวจสอบว่า Colab Tunnel หรือเซิร์ฟเวอร์บนเครื่องยังเปิดอยู่'
    );
  }

  if (!submitResp.ok) {
    let detail = `ส่งงานไม่สำเร็จ (HTTP ${submitResp.status})`;
    try {
      const errJson = await submitResp.json();
      if (errJson?.detail) detail = String(errJson.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  const created = (await submitResp.json()) as { job_id: string; message_th?: string };
  const jobId = created.job_id;
  params.onProgress(0.06, created.message_th || 'รับงานเข้าคิวแล้ว กำลังประมวลผล...');

  let consecutiveErrors = 0;
  while (true) {
    await new Promise((resolve) => window.setTimeout(resolve, 900));

    let pollResp: Response;
    try {
      pollResp = await fetch(`${endpoint}/api/jobs/${encodeURIComponent(jobId)}`, {
        method: 'GET',
        cache: 'no-store',
      });
      consecutiveErrors = 0;
    } catch {
      consecutiveErrors += 1;
      if (consecutiveErrors >= 10) {
        throw new Error('ขาดการติดต่อกับเซิร์ฟเวอร์เกิน 9 วินาที (แท็บ Google Colab อาจหยุดทำงาน)');
      }
      continue;
    }

    if (!pollResp.ok) {
      let detail = `ตรวจสอบสถานะงานล้มเหลว (HTTP ${pollResp.status})`;
      try {
        const errJson = await pollResp.json();
        if (errJson?.detail) detail = String(errJson.detail);
      } catch {
        // ignore
      }
      throw new Error(detail);
    }

    const statusData = (await pollResp.json()) as JobStatusResponse;
    params.onProgress(statusData.progress ?? 0.1, statusData.message_th || 'กำลังประมวลผล...');

    if (statusData.status === 'completed' && statusData.result) {
      return statusData.result;
    }

    if (statusData.status === 'failed') {
      throw new Error(statusData.error_th || statusData.message_th || 'การสร้างซับไตเติลล้มเหลว');
    }
  }
}

export async function runRemoteSubtitleJob(
  params: SubmitSubtitleJobParams
): Promise<PipelineJobResult> {
  const requestedDevice = params.device ?? 'auto';
  try {
    return await submitAndPollSingleSubtitleJob(params, requestedDevice);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const isLegacyCudaLibMissing =
      requestedDevice !== 'cpu' &&
      /(libcublas|libcudnn|libcudart|cannot be loaded|is not found)/i.test(msg);
    if (isLegacyCudaLibMissing) {
      params.onProgress(
        0.08,
        'เซิร์ฟเวอร์ขาดไลบรารี CUDA 12 — กำลังสลับเป็นโหมด CPU สำรองอัตโนมัติ...'
      );
      return submitAndPollSingleSubtitleJob(params, 'cpu');
    }
    throw err;
  }
}
