import type {
  AspectRatioKey,
  ColorThemeKey,
  FitMode,
  FpsOption,
  MediaInputType,
  VideoLoopMode,
  WaveformColorMix,
  WaveformLayoutConfig,
  WaveformStyle,
} from './presets';
import { encodeWav } from './dsp';
import { generate3dOverlayPython } from './colab3dOverlay';
import { SUBTITLE_BACKEND_BUNDLE_B64 } from '../subtitleStudio/embeddedBackendBundle';

export type RenderEngineMode = 'auto' | 'colab' | 'local';

export const COLAB_SERVER_VERSION = '2026.12.30-tunnel2';

export const COLAB_GITHUB_NOTEBOOK_URL =
  `https://colab.research.google.com/github/MIXIMAGE-BY-ZERODAY/miximage-sub/blob/v${COLAB_SERVER_VERSION}/web/colab/MixImage_Studio_Colab_GPU.ipynb`;

const STORAGE_KEY_COLAB_URL = 'miximage_colab_gpu_url_v1';
const STORAGE_KEY_ENGINE_MODE = 'miximage_render_engine_mode_v1';

export interface ColabHealthStatus {
  ok: boolean;
  gpu: string;
  encoder: string;
  cuda: boolean;
  version?: string;
  isOutdated?: boolean;
  driveMounted?: boolean;
  driveRenderDir?: string;
  error?: string;
}

export interface ColabRenderProgress {
  pct: number;
  frame: number;
  totalFrames: number;
  renderFps: number;
  etaSec: number;
  message: string;
  gpu: string;
  encoder: string;
  directDownloadUrl?: string;
}

export interface ColabRenderJobPayload {
  width: number;
  height: number;
  fps: FpsOption;
  ratio: AspectRatioKey;
  fitMode: FitMode;
  mediaType: MediaInputType;
  videoLoopMode: VideoLoopMode;
  videoSpeed: number;
  videoDuration?: number;
  style: WaveformStyle;
  theme: ColorThemeKey;
  colorMix: WaveformColorMix;
  bassIntensity: number;
  showWaveform: boolean;
  waveformLayout: WaveformLayoutConfig;
  durationSec: number;
  saveToDrive?: boolean;
  outputFileName?: string;
  overlayBlendMode?: 'screen' | 'lighter';
  overlayOpacity?: number;
  overlayScale?: number;
  overlaySpeed?: number;
  overlayLoopMode?: VideoLoopMode;
  overlayFitMode?: 'cover' | 'center';
  overlayVideoDuration?: number;
}

export class ColabUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ColabUnavailableError';
  }
}

export function normalizeColabUrl(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return '';
  const tunnelFull = trimmed.match(
    /https?:\/\/[a-zA-Z0-9-]+\.(?:trycloudflare\.com|lhr\.life)/i
  );
  if (tunnelFull) return tunnelFull[0].toLowerCase();
  const cfBare = trimmed.match(/^([a-zA-Z0-9-]+\.(?:trycloudflare\.com|lhr\.life))\/*$/i);
  if (cfBare) return `https://${cfBare[1].toLowerCase()}`;
  const withProto = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
  return withProto.replace(/\/+$/, '');
}

export function getSavedColabUrl(): string {
  try {
    if (typeof localStorage === 'undefined') return '';
    return normalizeColabUrl(localStorage.getItem(STORAGE_KEY_COLAB_URL) || '');
  } catch {
    return '';
  }
}

export function saveColabUrl(url: string): string {
  const normalized = normalizeColabUrl(url);
  try {
    if (typeof localStorage !== 'undefined') {
      if (normalized) {
        localStorage.setItem(STORAGE_KEY_COLAB_URL, normalized);
      } else {
        localStorage.removeItem(STORAGE_KEY_COLAB_URL);
      }
    }
  } catch {
    // ignore storage errors
  }
  return normalized;
}

export function getSavedRenderEngineMode(): RenderEngineMode {
  try {
    if (typeof localStorage === 'undefined') return 'auto';
    const raw = localStorage.getItem(STORAGE_KEY_ENGINE_MODE);
    if (raw === 'colab' || raw === 'local' || raw === 'auto') return raw;
    return 'auto';
  } catch {
    return 'auto';
  }
}

export function saveRenderEngineMode(mode: RenderEngineMode): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(STORAGE_KEY_ENGINE_MODE, mode);
    }
  } catch {
    // ignore storage errors
  }
}

export async function shutdownColabRuntime(rawUrl: string): Promise<boolean> {
  const baseUrl = normalizeColabUrl(rawUrl);
  if (!baseUrl) return false;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 6000);
  try {
    const res = await fetch(`${baseUrl}/shutdown`, {
      method: 'POST',
      mode: 'cors',
      signal: controller.signal,
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

export async function checkColabHealth(
  rawUrl: string,
  timeoutMs = 9000
): Promise<ColabHealthStatus> {
  const baseUrl = normalizeColabUrl(rawUrl);
  if (!baseUrl) {
    return { ok: false, gpu: '', encoder: '', cuda: false, error: 'ยังไม่ได้ระบุลิงก์ Colab GPU' };
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${baseUrl}/health`, {
      method: 'GET',
      mode: 'cors',
      cache: 'no-store',
      signal: controller.signal,
    });
    if (!res.ok) {
      return {
        ok: false,
        gpu: '',
        encoder: '',
        cuda: false,
        error: `Colab ตอบกลับ HTTP ${res.status}`,
      };
    }
    const data = (await res.json()) as {
      ok?: boolean;
      gpu?: string;
      encoder?: string;
      cuda?: boolean;
      version?: string;
      driveMounted?: boolean;
      driveRenderDir?: string;
    };
    if (!data?.ok) {
      return {
        ok: false,
        gpu: '',
        encoder: '',
        cuda: false,
        error: 'Colab Server ยังไม่พร้อมรับงาน',
      };
    }
    const serverVersion = typeof data.version === 'string' ? data.version.trim() : '';
    return {
      ok: true,
      gpu: data.gpu || 'Google Colab GPU',
      encoder: data.encoder || 'h264',
      cuda: Boolean(data.cuda),
      version: serverVersion || undefined,
      isOutdated: serverVersion !== COLAB_SERVER_VERSION,
      driveMounted: Boolean(data.driveMounted),
      driveRenderDir: data.driveRenderDir,
    };
  } catch (err) {
    const msg =
      err instanceof Error && err.name === 'AbortError'
        ? 'เชื่อมต่อ Colab เกินเวลา (หมดโควตาหรือปิด Session แล้ว)'
        : 'ไม่สามารถเชื่อมต่อ Colab Server ได้';
    return { ok: false, gpu: '', encoder: '', cuda: false, error: msg };
  } finally {
    clearTimeout(timer);
  }
}

function sliceAudioToMonoWavBlob(
  audioSamples: Float32Array,
  audioBuffer: AudioBuffer | null,
  audioSampleRate: number,
  startTimeSec: number,
  durationSec: number
): Blob {
  const sr = audioBuffer ? audioBuffer.sampleRate : audioSampleRate;
  const srcLen = audioBuffer ? audioBuffer.length : audioSamples.length;
  const startIdx = Math.max(0, Math.round(startTimeSec * sr));
  const totalSamples = Math.max(1, Math.round(durationSec * sr));
  const slice = new Float32Array(totalSamples);

  if (audioBuffer) {
    const channels = audioBuffer.numberOfChannels;
    const chArrays = Array.from({ length: channels }, (_, c) => audioBuffer.getChannelData(c));
    for (let i = 0; i < totalSamples; i++) {
      const idx = (startIdx + i) % srcLen;
      let sum = 0;
      for (let c = 0; c < channels; c++) sum += chArrays[c][idx];
      slice[i] = sum / channels;
    }
  } else {
    for (let i = 0; i < totalSamples; i++) {
      slice[i] = audioSamples[(startIdx + i) % srcLen];
    }
  }

  const wavBytes = encodeWav(slice, sr);
  return new Blob([wavBytes.buffer as ArrayBuffer], { type: 'audio/wav' });
}

async function imageElementToBlob(img: HTMLImageElement): Promise<Blob> {
  const w = img.naturalWidth || img.width || 1080;
  const h = img.naturalHeight || img.height || 1080;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('ไม่สามารถเตรียมไฟล์ภาพสำหรับส่งไป Colab ได้');
  ctx.drawImage(img, 0, 0, w, h);
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('แปลงไฟล์ภาพไม่สำเร็จ'))),
      'image/png'
    );
  });
}

const waitMs = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error('RENDER_ABORTED'));
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error('RENDER_ABORTED'));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });

export async function renderVideoOnColab(options: {
  colabUrl: string;
  payload: ColabRenderJobPayload;
  imageEl: HTMLImageElement | null;
  videoSrc: string | null;
  overlayVideoSrc?: string | null;
  subtitleAss?: string | null;
  audioSamples: Float32Array;
  audioBuffer: AudioBuffer | null;
  audioSampleRate: number;
  startTimeSec: number;
  onProgress: (info: ColabRenderProgress) => void;
  signal?: AbortSignal;
}): Promise<{
  blob: Blob | null;
  gpu: string;
  encoder: string;
  driveSaved?: boolean;
  drivePath?: string;
  directDownloadUrl?: string;
}> {
  const {
    colabUrl,
    payload,
    imageEl,
    videoSrc,
    overlayVideoSrc = null,
    subtitleAss = null,
    audioSamples,
    audioBuffer,
    audioSampleRate,
    startTimeSec,
    onProgress,
    signal,
  } = options;

  const baseUrl = normalizeColabUrl(colabUrl);
  if (!baseUrl) {
    throw new ColabUnavailableError('ยังไม่ได้ตั้งค่าลิงก์ Colab GPU Server');
  }

  const health = await checkColabHealth(baseUrl, 5000);
  if (!health.ok) {
    throw new ColabUnavailableError(health.error || 'Colab GPU ไม่พร้อมใช้งาน');
  }

  if (signal?.aborted) throw new Error('RENDER_ABORTED');

  onProgress({
    pct: 3,
    frame: 0,
    totalFrames: Math.max(1, Math.round(payload.durationSec * payload.fps)),
    renderFps: 0,
    etaSec: 0,
    message: `เชื่อมต่อ ${health.gpu} (${health.encoder}) สำเร็จ — กำลังส่งไฟล์สื่อ...`,
    gpu: health.gpu,
    encoder: health.encoder,
  });

  // 1. Prepare media & trimmed WAV blobs
  let mediaBlob: Blob;
  let mediaFilename: string;
  if (payload.mediaType === 'video' && videoSrc) {
    const mediaRes = await fetch(videoSrc, { signal });
    if (!mediaRes.ok) throw new Error('ไม่สามารถอ่านไฟล์วิดีโอต้นฉบับได้');
    mediaBlob = await mediaRes.blob();
    mediaFilename = mediaBlob.type.includes('webm') ? 'media.webm' : 'media.mp4';
  } else if (imageEl) {
    mediaBlob = await imageElementToBlob(imageEl);
    mediaFilename = 'artwork.png';
  } else {
    throw new Error('ไม่พบไฟล์ภาพหรือวิดีโอสำหรับส่งไป Colab');
  }

  const audioBlob = sliceAudioToMonoWavBlob(
    audioSamples,
    audioBuffer,
    audioSampleRate,
    startTimeSec,
    payload.durationSec
  );

  const form = new FormData();
  form.append('media', mediaBlob, mediaFilename);
  form.append('audio', audioBlob, 'audio.wav');
  if (overlayVideoSrc && payload.overlayBlendMode) {
    const ovRes = await fetch(overlayVideoSrc, { signal });
    if (ovRes.ok) {
      const ovBlob = await ovRes.blob();
      const ovName = ovBlob.type.includes('webm') ? 'overlay.webm' : 'overlay.mp4';
      form.append('overlay', ovBlob, ovName);
    }
  }
  if (subtitleAss && subtitleAss.trim().length > 0) {
    form.append(
      'subtitle',
      new Blob([subtitleAss], { type: 'text/plain;charset=utf-8' }),
      'subtitles.ass'
    );
  }
  form.append('config', JSON.stringify(payload));

  // 2. Start async render job on Colab
  let startRes: Response;
  try {
    startRes = await fetch(`${baseUrl}/render/start`, {
      method: 'POST',
      mode: 'cors',
      body: form,
      signal,
    });
  } catch (err) {
    if (signal?.aborted) throw new Error('RENDER_ABORTED');
    throw new ColabUnavailableError(
      err instanceof Error ? `ส่งงานไป Colab ไม่สำเร็จ: ${err.message}` : 'ส่งงานไป Colab ไม่สำเร็จ'
    );
  }

  if (!startRes.ok) {
    const errText = await startRes.text().catch(() => '');
    throw new ColabUnavailableError(
      `Colab ปฏิเสธงาน (HTTP ${startRes.status})${errText ? `: ${errText.slice(0, 120)}` : ''}`
    );
  }

  const startData = (await startRes.json()) as { jobId?: string };
  const jobId = startData?.jobId;
  if (!jobId) {
    throw new ColabUnavailableError('Colab ไม่ได้ส่งรหัส Job ID กลับมา');
  }

  const onAbort = () => {
    fetch(`${baseUrl}/render/cancel/${encodeURIComponent(jobId)}`, {
      method: 'POST',
      mode: 'cors',
    }).catch(() => {});
  };
  signal?.addEventListener('abort', onAbort, { once: true });

  // 3. Poll status until done (resilient to transient tunnel blips; falls back on Colab disconnect)
  let consecutiveNetworkFailures = 0;
  let finishedFileSize = 0;
  let driveSaved = false;
  let drivePath = '';
  try {
    while (true) {
      if (signal?.aborted) throw new Error('RENDER_ABORTED');

      let stRes: Response;
      try {
        stRes = await fetch(`${baseUrl}/render/status/${encodeURIComponent(jobId)}`, {
          method: 'GET',
          mode: 'cors',
          cache: 'no-store',
          signal,
        });
        consecutiveNetworkFailures = 0;
      } catch (err) {
        if (signal?.aborted) throw new Error('RENDER_ABORTED');
        consecutiveNetworkFailures++;
        if (consecutiveNetworkFailures >= 4) {
          throw new ColabUnavailableError(
            'ขาดการเชื่อมต่อกับ Google Colab ระหว่างเรนเดอร์ (Session ถูกตัดหรือโควตาหมด)'
          );
        }
        await waitMs(1200, signal);
        continue;
      }

      if (stRes.status === 502 || stRes.status === 503 || stRes.status === 524 || stRes.status === 404) {
        consecutiveNetworkFailures++;
        if (consecutiveNetworkFailures >= 3) {
          throw new ColabUnavailableError(
            `Google Colab หยุดทำงานกลางคัน (HTTP ${stRes.status}) — อาจหมดโควตา GPU`
          );
        }
        await waitMs(1200, signal);
        continue;
      }

      if (!stRes.ok) {
        throw new ColabUnavailableError(`Colab status error HTTP ${stRes.status}`);
      }

      const st = (await stRes.json()) as {
        status?: string;
        progress?: number;
        frame?: number;
        totalFrames?: number;
        renderFps?: number;
        etaSec?: number;
        fileSize?: number;
        driveSaved?: boolean;
        drivePath?: string;
        message?: string;
        error?: string;
        gpu?: string;
        encoder?: string;
      };

      const gpuLabel = st.gpu || health.gpu;
      const encLabel = st.encoder || health.encoder;

      if (st.status === 'error') {
        throw new ColabUnavailableError(st.error || 'Colab เกิดข้อผิดพลาดระหว่างเรนเดอร์');
      }
      if (st.status === 'cancelled') {
        throw new Error('RENDER_ABORTED');
      }

      const renderPct = Math.min(89, Math.max(5, Math.round((st.progress ?? 5) * 0.9)));
      onProgress({
        pct: renderPct,
        frame: st.frame ?? 0,
        totalFrames: st.totalFrames ?? Math.max(1, Math.round(payload.durationSec * payload.fps)),
        renderFps: st.renderFps ?? 0,
        etaSec: st.etaSec ?? 0,
        message: st.message || `Colab GPU (${gpuLabel}) กำลังเรนเดอร์...`,
        gpu: gpuLabel,
        encoder: encLabel,
      });

      if (st.status === 'done') {
        finishedFileSize = Number(st.fileSize || 0);
        driveSaved = Boolean(st.driveSaved);
        drivePath = st.drivePath || '';
        break;
      }

      await waitMs(750, signal);
    }

    // 4. Direct Google Drive save fast path (skips 100+ MB tunnel transfer to eliminate stalls!)
    const totalFramesEst = Math.max(1, Math.round(payload.durationSec * payload.fps));
    const directDownloadUrl = `${baseUrl}/render/result/${encodeURIComponent(jobId)}`;
    if (driveSaved && payload.saveToDrive) {
      onProgress({
        pct: 100,
        frame: totalFramesEst,
        totalFrames: totalFramesEst,
        renderFps: 0,
        etaSec: 0,
        message: `บันทึกไฟล์ตรงลง Google Drive เรียบร้อยแล้ว! (${drivePath})`,
        gpu: health.gpu,
        encoder: health.encoder,
        directDownloadUrl,
      });
      return {
        blob: null,
        gpu: health.gpu,
        encoder: health.encoder,
        driveSaved: true,
        drivePath,
        directDownloadUrl,
      };
    }

    const CHUNK_SIZE = 2 * 1024 * 1024;
    let blob: Blob;

    if (finishedFileSize > 0) {
      const totalMb = (finishedFileSize / (1024 * 1024)).toFixed(1);
      onProgress({
        pct: 90,
        frame: totalFramesEst,
        totalFrames: totalFramesEst,
        renderFps: 0,
        etaSec: 0,
        message: `เรนเดอร์เสร็จแล้ว! กำลังรับไฟล์ .MP4 (0.0 / ${totalMb} MB)...`,
        gpu: health.gpu,
        encoder: health.encoder,
        directDownloadUrl,
      });

      const numChunks = Math.ceil(finishedFileSize / CHUNK_SIZE);
      const parts: Uint8Array[] = new Array(numChunks);
      const chunkProgress = new Float64Array(numChunks);
      let nextIdx = 0;
      let lastReportAt = 0;

      const emitDlProgress = (force = false) => {
        const now = performance.now();
        if (!force && now - lastReportAt < 250) return;
        lastReportAt = now;
        let sum = 0;
        for (let i = 0; i < numChunks; i++) sum += chunkProgress[i];
        const dlRatio = Math.min(1, sum / finishedFileSize);
        const dlPct = Math.min(99, 90 + Math.floor(dlRatio * 9));
        const recMb = (sum / (1024 * 1024)).toFixed(1);
        onProgress({
          pct: dlPct,
          frame: totalFramesEst,
          totalFrames: totalFramesEst,
          renderFps: 0,
          etaSec: 0,
          message: `เรนเดอร์เสร็จแล้ว — กำลังรับไฟล์ .MP4 (${recMb} / ${totalMb} MB)...`,
          gpu: health.gpu,
          encoder: health.encoder,
          directDownloadUrl,
        });
      };

      const downloadOneChunk = async (idx: number): Promise<void> => {
        const offset = idx * CHUNK_SIZE;
        const length = Math.min(CHUNK_SIZE, finishedFileSize - offset);
        const url = `${baseUrl}/render/chunk/${encodeURIComponent(jobId)}?offset=${offset}&length=${length}`;

        let lastErr: unknown = null;
        for (let attempt = 1; attempt <= 4; attempt++) {
          if (signal?.aborted) throw new Error('RENDER_ABORTED');
          chunkProgress[idx] = 0;
          const chunkCtrl = new AbortController();
          const onParentAbort = () => chunkCtrl.abort();
          signal?.addEventListener('abort', onParentAbort, { once: true });
          const timer = setTimeout(() => chunkCtrl.abort(), 60_000);
          try {
            const res = await fetch(url, {
              method: 'GET',
              mode: 'cors',
              cache: 'no-store',
              signal: chunkCtrl.signal,
            });
            if (!res.ok) {
              throw new Error(`HTTP ${res.status}`);
            }

            let merged: Uint8Array;
            if (res.body && typeof res.body.getReader === 'function') {
              const reader = res.body.getReader();
              merged = new Uint8Array(length);
              let pos = 0;
              while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                if (value) {
                  if (pos + value.byteLength > length) {
                    throw new Error('ขนาดข้อมูลเกินกว่าที่ร้องขอ');
                  }
                  merged.set(value, pos);
                  pos += value.byteLength;
                  chunkProgress[idx] = pos;
                  emitDlProgress(false);
                }
              }
              if (pos !== length) {
                throw new Error(`รับข้อมูลไม่ครบ (${pos}/${length})`);
              }
            } else {
              const buf = new Uint8Array(await res.arrayBuffer());
              if (buf.byteLength !== length) {
                throw new Error(`รับข้อมูลไม่ครบ (${buf.byteLength}/${length})`);
              }
              merged = buf;
              chunkProgress[idx] = length;
            }

            parts[idx] = merged;
            emitDlProgress(true);
            return;
          } catch (err) {
            if (signal?.aborted) throw new Error('RENDER_ABORTED');
            chunkProgress[idx] = 0;
            lastErr = err;
            if (attempt < 4) {
              await waitMs(800 * attempt, signal);
            }
          } finally {
            clearTimeout(timer);
            signal?.removeEventListener('abort', onParentAbort);
          }
        }
        throw new ColabUnavailableError(
          `รับไฟล์ MP4 จาก Colab ไม่สำเร็จ (${lastErr instanceof Error ? lastErr.message : 'network error'})`
        );
      };

      const concurrency = Math.min(2, numChunks);
      const workers = Array.from({ length: concurrency }, async () => {
        while (true) {
          const idx = nextIdx++;
          if (idx >= numChunks) return;
          await downloadOneChunk(idx);
        }
      });
      await Promise.all(workers);
      blob = new Blob(parts as BlobPart[], { type: 'video/mp4' });

      fetch(`${baseUrl}/render/ack/${encodeURIComponent(jobId)}`, {
        method: 'POST',
        mode: 'cors',
      }).catch(() => {});
    } else {
      onProgress({
        pct: 92,
        frame: totalFramesEst,
        totalFrames: totalFramesEst,
        renderFps: 0,
        etaSec: 0,
        message: `เรนเดอร์บน ${health.gpu} เสร็จแล้ว — กำลังรับไฟล์ .MP4 กลับเข้าเครื่อง...`,
        gpu: health.gpu,
        encoder: health.encoder,
        directDownloadUrl,
      });

      const dlRes = await fetch(directDownloadUrl, {
        method: 'GET',
        mode: 'cors',
        signal,
      });
      if (!dlRes.ok) {
        throw new ColabUnavailableError(`ดึงไฟล์ MP4 จาก Colab ไม่สำเร็จ (HTTP ${dlRes.status})`);
      }
      blob = await dlRes.blob();
    }

    if (blob.size < 1024) {
      throw new ColabUnavailableError('ไฟล์ MP4 จาก Colab ไม่สมบูรณ์');
    }

    onProgress({
      pct: 100,
      frame: Math.max(1, Math.round(payload.durationSec * payload.fps)),
      totalFrames: Math.max(1, Math.round(payload.durationSec * payload.fps)),
      renderFps: 0,
      etaSec: 0,
      message: `เรนเดอร์ผ่าน Colab GPU (${health.gpu} · ${health.encoder}) เสร็จสมบูรณ์!`,
      gpu: health.gpu,
      encoder: health.encoder,
    });

    return {
      blob: new Blob([blob], { type: 'video/mp4' }),
      gpu: health.gpu,
      encoder: health.encoder,
      driveSaved,
      drivePath: drivePath || undefined,
      directDownloadUrl,
    };
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }
}

export function generateColabServerPython(): string {
  return `import json
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

try:
    import torch
    import torch.nn.functional as F
    HAS_CUDA = bool(torch.cuda.is_available())
    if HAS_CUDA:
        torch.backends.cudnn.benchmark = True
except Exception:
    torch = None
    F = None
    HAS_CUDA = False


def detect_gpu_and_encoder():
    gpu_name = "Colab CPU"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="ignore").strip()
        if out:
            gpu_name = out.splitlines()[0].strip()
    except Exception:
        pass

    # Probe hardware NVENC (works on L4 / T4 / G4; A100 has no NVENC silicon so it falls back to fast multi-core libx264)
    encoder = "libx264"
    try:
        probe = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", "-f", "null", "-"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        if probe.returncode == 0:
            encoder = "h264_nvenc"
    except Exception:
        pass

    return gpu_name, encoder


GPU_NAME, VIDEO_ENCODER = detect_gpu_and_encoder()
SERVER_VERSION = "${COLAB_SERVER_VERSION}"
print(f"[MixImage Colab GPU Turbo] v{SERVER_VERSION} | GPU: {GPU_NAME} | Encoder: {VIDEO_ENCODER} | CUDA Batch: {HAS_CUDA}")

app = FastAPI(title="MixImage Studio Colab GPU Turbo Renderer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS = {}
JOBS_LOCK = threading.Lock()


def hex_to_bgr(hex_str, fallback=(255, 240, 0)):
    if not isinstance(hex_str, str):
        return fallback
    clean = hex_str.strip().lstrip("#")
    if len(clean) == 3:
        clean = "".join(ch * 2 for ch in clean)
    if len(clean) == 6:
        try:
            r = int(clean[0:2], 16)
            g = int(clean[2:4], 16)
            b = int(clean[4:6], 16)
            return (b, g, r)
        except Exception:
            return fallback
    return fallback


def lerp_bgr(c1, c2, t):
    t = max(0.0, min(1.0, float(t)))
    return (
        int(round(c1[0] * (1.0 - t) + c2[0] * t)),
        int(round(c1[1] * (1.0 - t) + c2[1] * t)),
        int(round(c1[2] * (1.0 - t) + c2[2] * t)),
    )


def sample_color3_bgr(c1, c_mid, c2, u):
    u = max(0.0, min(1.0, float(u)))
    if u <= 0.5:
        return lerp_bgr(c1, c_mid, u * 2.0)
    return lerp_bgr(c_mid, c2, (u - 0.5) * 2.0)


def fit_frame_to_canvas(img, target_w, target_h, fit_mode):
    ih, iw = img.shape[:2]
    if iw <= 0 or ih <= 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)

    canvas = np.full((target_h, target_w, 3), (18, 12, 8), dtype=np.uint8)

    if fit_mode == "cover":
        scale = max(target_w / iw, target_h / ih)
        nw, nh = max(2, int(round(iw * scale))), max(2, int(round(ih * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x0 = (nw - target_w) // 2
        y0 = (nh - target_h) // 2
        return resized[y0:y0 + target_h, x0:x0 + target_w].copy()

    if fit_mode == "blur_pad":
        bg_small = cv2.resize(img, (max(48, target_w // 12), max(48, target_h // 12)), interpolation=cv2.INTER_AREA)
        bg_blur = cv2.resize(bg_small, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        canvas = (bg_blur.astype(np.float32) * 0.45).astype(np.uint8)
        scale_f = min(target_w / iw, target_h / ih)
    else:
        scale_f = min(target_w / iw, target_h / ih) * 0.88

    nw, nh = max(2, int(round(iw * scale_f))), max(2, int(round(ih * scale_f)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale_f < 1 else cv2.INTER_LINEAR)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _apply_ar_envelope(arr, attack, release):
    out = np.empty_like(arr, dtype=np.float32)
    if len(arr) == 0:
        return out
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, len(arr)):
        v = float(arr[i])
        if v > prev:
            prev = attack * v + (1.0 - attack) * prev
        else:
            prev = release * v + (1.0 - release) * prev
        out[i] = prev
    return out


def analyze_audio(audio_path, fps, duration_sec, n_bars=64):
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    if len(y) == 0:
        y = np.zeros(int(sr * max(1.0, duration_sec)), dtype=np.float32)
    total_frames = max(1, int(round(duration_sec * fps)))
    hop = max(64, int(round(sr / float(fps))))
    fps_scale = 30.0 / max(15.0, float(fps))

    # 1. Centered STFT (2048) & tighter Hann-weighted centered RMS (1024) for 0ms transient accuracy
    n_fft = 2048
    stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    bass_mask = (freqs >= 20) & (freqs <= 150)
    bass_raw = stft_mag[bass_mask].mean(axis=0) if np.any(bass_mask) else np.zeros(stft_mag.shape[1], dtype=np.float32)

    rms_raw = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop, center=True)[0]

    mel = librosa.feature.melspectrogram(
        S=stft_mag ** 2,
        sr=sr,
        n_mels=n_bars,
        fmin=30,
        fmax=min(12000, sr // 2),
    )

    # Exact sample-accurate timestamps (frame k sits at k * hop / sr — ZERO linspace drift on long songs!)
    dst_sec = np.arange(total_frames, dtype=np.float64) / float(fps)
    bass_t = np.arange(len(bass_raw), dtype=np.float64) * (float(hop) / float(sr))
    rms_t = np.arange(len(rms_raw), dtype=np.float64) * (float(hop) / float(sr))
    mel_t = np.arange(mel.shape[1], dtype=np.float64) * (float(hop) / float(sr))

    # 2. Dedicated Bass-Sync Envelope (20-150Hz) + Onset Flux (Background Image Punch ONLY)
    bass_norm = np.interp(dst_sec, bass_t, bass_raw / (float(bass_raw.max()) + 1e-8))
    bass_attack = 1.0 - ((1.0 - 0.82) ** fps_scale)
    bass_release = 1.0 - ((1.0 - 0.28) ** fps_scale)
    bass_env = _apply_ar_envelope(np.clip(bass_norm, 0.0, 1.0).astype(np.float32), bass_attack, bass_release)
    bass_env = gaussian_filter1d(np.clip(bass_env, 0.0, 1.0) ** 1.35, sigma=max(0.55, 0.7 / fps_scale))

    onset_win = max(4, int(round(8.0 / fps_scale)))
    onset_raw = np.zeros(total_frames, dtype=np.float32)
    for f_i in range(total_frames):
        s0 = max(0, f_i - onset_win)
        if f_i > s0:
            onset_raw[f_i] = min(1.0, max(0.0, float(bass_env[f_i] - bass_env[s0:f_i].mean())))
    bass_onset_flux = gaussian_filter1d(onset_raw, sigma=max(0.45, 0.55 / fps_scale))

    # 3. Tight RMS loudness envelope with adaptive dynamic contrast (Recorder-style & Timeline)
    rms_aligned = np.interp(dst_sec, rms_t, rms_raw)
    p10 = float(np.percentile(rms_aligned, 10)) if len(rms_aligned) > 0 else 0.0
    p98 = float(np.percentile(rms_aligned, 98)) if len(rms_aligned) > 0 else float(rms_aligned.max() + 1e-8)
    dyn_floor = p10 * 0.65
    dyn_span = max(float(rms_aligned.max()) * 0.15, p98 - dyn_floor, 1e-8)
    amp_lin = np.clip((rms_aligned - dyn_floor) / dyn_span, 0.0, 1.0) ** 1.28
    amp_attack = 1.0 - ((1.0 - 0.96) ** fps_scale)
    amp_release = 1.0 - ((1.0 - 0.36) ** fps_scale)
    amp_env = _apply_ar_envelope(amp_lin.astype(np.float32), amp_attack, amp_release)
    amp_env = gaussian_filter1d(np.clip(amp_env, 0.0, 1.0), sigma=max(0.28, 0.32 / fps_scale))

    # 4. 64-band Mel spectrogram with perceptual frequency tilt + adaptive ref + AR envelope (matching dsp.ts)
    tilt = (1.0 + (np.arange(n_bars, dtype=np.float32) / max(1, n_bars - 1)) ** 1.15 * 8.5)[:, None]
    mel_w = mel * tilt
    global_max = float(mel_w.max()) + 1e-10
    mel_attack = 1.0 - ((1.0 - 0.97) ** fps_scale)
    mel_release = 1.0 - ((1.0 - 0.28) ** fps_scale)
    mel_frames = np.zeros((n_bars, total_frames), dtype=np.float32)
    for b in range(n_bars):
        local_max = float(mel_w[b].max())
        ref_max = max(global_max * 0.06, local_max * 0.68 + global_max * 0.32, 1e-10)
        ratio = np.maximum(1e-10, mel_w[b] / ref_max)
        db = 10.0 * np.log10(ratio)
        raw_norm = np.clip((db + 42.0) / 42.0, 0.0, 1.0)
        smooth_norm = raw_norm * raw_norm * (3.0 - 2.0 * raw_norm)
        shaped = (smooth_norm ** 1.18).astype(np.float32)
        aligned = np.interp(dst_sec, mel_t, shaped).astype(np.float32)
        env_row = _apply_ar_envelope(aligned, mel_attack, mel_release)
        mel_frames[b] = gaussian_filter1d(np.clip(env_row, 0.0, 1.0), sigma=max(0.32, 0.38 / fps_scale))

    # 5-tap spatial smoothing across adjacent Mel bands
    if n_bars >= 3:
        mel_pad = np.pad(mel_frames, ((2, 2), (0, 0)), mode="edge")
        mel_frames = np.clip(
            mel_pad[:-4] * 0.09
            + mel_pad[1:-3] * 0.23
            + mel_pad[2:-2] * 0.36
            + mel_pad[3:-1] * 0.23
            + mel_pad[4:] * 0.09,
            0.0,
            1.0,
        ).astype(np.float32)

    return (
        bass_env.astype(np.float32),
        bass_onset_flux.astype(np.float32),
        amp_env.astype(np.float32),
        mel_frames,
    )


def build_profile_fast(spec_col, count, is_time_mode, smooth_passes=2):
    n_spec = len(spec_col)
    if is_time_mode:
        u = np.linspace(0.0, n_spec - 1, count)
        vals = np.interp(u, np.arange(n_spec), spec_col)
        edge = np.minimum(np.linspace(0.0, 1.0, count), np.linspace(1.0, 0.0, count))
        fade = np.where(edge < 0.06, edge / 0.06, 1.0)
        vals = vals * fade
    else:
        half = (count + 1) // 2
        d = np.linspace(0.0, 1.0, half)
        band_pos = np.clip((d ** 0.9) * 0.86, 0.0, 0.95) * (n_spec - 1)
        half_vals = np.interp(band_pos, np.arange(n_spec), spec_col)
        half_vals *= np.cos(d * math.pi * 0.5) ** 0.72
        vals = np.empty(count, dtype=np.float32)
        rev = half_vals[::-1]
        vals[:half] = rev
        vals[count - half:] = half_vals

    # Ultra-fast 3-tap box smooth (5x faster than scipy gaussian_filter1d in tight loops)
    for _ in range(smooth_passes):
        padded = np.pad(vals, 1, mode="edge")
        vals = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    return np.clip(vals, 0.0, 1.0)


def prepare_waveform_plan(w, h, cfg):
    layout = cfg.get("waveformLayout") or {}
    opacity = float(layout.get("opacity", 1.0))
    show = bool(cfg.get("showWaveform", True)) and opacity > 0.005
    pos_x = float(layout.get("posX", 0.5))
    pos_y = float(layout.get("posY", 0.82))
    scale = float(layout.get("scale", 1.0))
    scale_x = float(layout.get("scaleX", scale))
    scale_y = float(layout.get("scaleY", scale))
    anim_mode = str(layout.get("animationMode", "spectrum"))
    is_time_mode = anim_mode in ("recorder", "timeline")
    style = str(cfg.get("style", "bars_3d"))

    cmix = cfg.get("colorMix") or {}
    c1 = hex_to_bgr(cmix.get("c1", "#00F0FF"), (255, 240, 0))
    c_mid = hex_to_bgr(cmix.get("c2", "#8A2BE2"), (226, 43, 138))
    c2 = hex_to_bgr(cmix.get("c3", "#FF00A0"), (160, 0, 255))

    ax = int(round(w * pos_x))
    ay = int(round(h * pos_y))
    span_w = w * 0.84 * scale_x
    wf_h = h * scale_y
    x_start = ax - span_w * 0.5
    x_end = ax + span_w * 0.5
    sf = min(w, h) / 1080.0
    max_hh = wf_h * 0.175
    smoothness = min(1.0, max(0.0, float(layout.get("smoothness", 0.55))))
    trail_amount = min(1.0, max(0.0, float(layout.get("trailAmount", 0.4))))
    glow_intensity = min(1.8, max(0.2, float(layout.get("glowIntensity", 1.0))))
    smooth_bonus = int(round((smoothness - 0.35) * 6))

    # Compute tight vertical ROI band with generous bloom margin (full canvas for 3D styles!)
    if style.startswith("3d_"):
        roi_y0, roi_y1 = 0, h
    elif style == "orbital_silk_ring":
        base_ry = min(w, h) * 0.24 * scale_y
        max_disp = min(w, h) * 0.085 * ((scale_x + scale_y) * 0.5)
        pad_y = int(math.ceil(base_ry + max_disp + 64 * sf))
        roi_y0 = max(0, ((ay - pad_y) // 2) * 2)
        roi_y1 = min(h, ((ay + pad_y + 1) // 2) * 2)
    else:
        pad_y = int(math.ceil(max_hh * 1.65 + 64 * sf))
        roi_y0 = max(0, ((ay - pad_y) // 2) * 2)
        roi_y1 = min(h, ((ay + pad_y + 1) // 2) * 2)
    if roi_y1 - roi_y0 < 16:
        roi_y0, roi_y1 = 0, h
    local_ay = ay - roi_y0

    bar_styles = (
        "bars_3d", "layered_fluid", "prism_peaks", "mirror_needles", "silk_aura",
        "dj_club_eq", "seismic_line", "pixel_grid", "double_flame", "dot_halftone",
    )
    count_map = {
        "bars_3d": 36, "layered_fluid": 31, "prism_peaks": 35, "mirror_needles": 84,
        "silk_aura": 97, "dj_club_eq": 31, "seismic_line": 18, "pixel_grid": 48,
        "double_flame": 52, "dot_halftone": 54,
    }

    is_bar = style in bar_styles
    is_osc_time = (style == "smooth_osc" and is_time_mode)
    pts = count_map.get(style, 36) if is_bar else (220 if is_osc_time else 96)
    step = span_w / max(1, pts)
    bar_w = max(2, int(round(step * (0.62 if style in ("bars_3d", "prism_peaks", "dj_club_eq", "seismic_line") else 0.48))))

    colors = []
    xs = []
    is_linear_color = is_time_mode or style in (
        "bars_3d", "dot_halftone", "pixel_grid", "mesh_ribbon",
        "mirror_needles", "dot_mountains", "double_flame", "seismic_line",
    )
    for i in range(pts):
        u = i / max(1, pts - 1)
        col = sample_color3_bgr(c1, c_mid, c2, u) if is_linear_color else sample_color3_bgr(c2, c_mid, c1, 1.0 - abs(u - 0.5) * 2.0)
        colors.append(col)
        xs.append(int(round(x_start + (i + 0.5) * step)) if is_bar else int(round(x_start + u * span_w)))

    return {
        "show": show,
        "opacity": opacity,
        "smoothness": smoothness,
        "smooth_bonus": smooth_bonus,
        "trail_amount": trail_amount,
        "glow_intensity": glow_intensity,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "ax": ax,
        "c1": c1,
        "c_mid": c_mid,
        "c2": c2,
        "w": w,
        "h": h,
        "roi_y0": roi_y0,
        "roi_y1": roi_y1,
        "roi_h": roi_y1 - roi_y0,
        "local_ay": local_ay,
        "x_start": x_start,
        "x_end": x_end,
        "span_w": span_w,
        "wf_h": wf_h,
        "sf": sf,
        "max_hh": max_hh,
        "anim_mode": anim_mode,
        "is_time_mode": is_time_mode,
        "style": style,
        "is_bar": is_bar,
        "is_osc_time": is_osc_time,
        "pts": pts,
        "bar_w": bar_w,
        "colors": colors,
        "dark_colors": [lerp_bgr(c, (0, 0, 0), 0.62) for c in colors],
        "hi_colors": [lerp_bgr(c, (255, 255, 255), 0.55) for c in colors],
        "xs": xs,
        "fill_col": lerp_bgr(c1, c_mid, 0.5),
        "axis_col": lerp_bgr(c_mid, (0, 0, 0), 0.65),
    }


def _draw_waveform_pass(roi, spec_col, plan, time_sec):
    ay = plan["local_ay"]
    sf = plan["sf"]
    max_hh = plan["max_hh"]
    style = plan["style"]
    pts = plan["pts"]
    xs = plan["xs"]
    colors = plan["colors"]
    sb = plan.get("smooth_bonus", 0)
    c1, c_mid, c2 = plan["c1"], plan["c_mid"], plan["c2"]

    if plan["is_bar"]:
        sp = max(0, min(10, (3 if style == "silk_aura" else 2) + sb))
        prof = build_profile_fast(spec_col, pts, plan["is_time_mode"], smooth_passes=sp)
        bar_w = plan["bar_w"]
        min_hh = int(round(3 * sf))
        if style == "dot_halftone":
            dot_step_y = max(4.5, 6.5 * sf)
            max_dot_hh = plan["wf_h"] * 0.155
            for i in range(pts):
                cx = xs[i]
                hh = max(dot_step_y * 0.5, (float(prof[i]) ** 1.08) * max_dot_hh)
                exact_dots = hh / dot_step_y
                num_dots = max(1, int(math.ceil(exact_dots)))
                col_i = colors[i]
                for d in range(num_dots + 1):
                    dist_f = d / float(max(1, num_dots))
                    tip_fade = max(0.18, exact_dots - math.floor(exact_dots)) if d == num_dots else 1.0
                    a_d = (0.94 - dist_f * 0.42) * tip_fade
                    r = max(1, int(round(3.3 * (1.0 - dist_f * 0.58) * sf)))
                    dc = lerp_bgr((0, 0, 0), col_i, a_d)
                    dy = int(round(d * dot_step_y))
                    cv2.circle(roi, (cx, ay - dy), r, dc, -1, cv2.LINE_AA)
                    if d > 0:
                        cv2.circle(roi, (cx, ay + dy), r, dc, -1, cv2.LINE_AA)
        elif style == "pixel_grid":
            step_x = plan["span_w"] / float(max(1, pts))
            cell_w = max(3, int(round(step_x * 0.62)))
            cell_h = max(2, int(round(cell_w * 0.72 * plan["scale_y"])))
            gap_y = max(1, int(round(cell_h * 0.32)))
            max_half_cells = 8
            for i in range(pts):
                exact_c = max(0.5, min(float(max_half_cells), (float(prof[i]) ** 1.08) * max_half_cells))
                cnt = max(1, int(math.ceil(exact_c)))
                x0 = int(round(xs[i] - cell_w * 0.5))
                col_i = colors[i]
                hi_i = lerp_bgr(col_i, (255, 255, 255), 0.42)
                for b in range(cnt):
                    off = b * (cell_h + gap_y)
                    is_tip = (b == cnt - 1)
                    frac_t = exact_c - math.floor(exact_c)
                    tip_a = max(0.2, frac_t if frac_t > 0.01 else 1.0) if is_tip else 0.88
                    bc = lerp_bgr((0, 0, 0), hi_i if is_tip else col_i, tip_a)
                    y_top = ay - off - cell_h // 2
                    cv2.rectangle(roi, (x0, y_top), (x0 + cell_w, y_top + cell_h), bc, -1)
                    if b > 0:
                        y_bot = ay + off - cell_h // 2
                        cv2.rectangle(roi, (x0, y_bot), (x0 + cell_w, y_bot + cell_h), bc, -1)
        elif style == "double_flame":
            step_x = plan["span_w"] / float(max(1, pts))
            cell_w = max(3, int(round(step_x * 0.68)))
            cell_h = max(2, int(round(cell_w * 0.86 * plan["scale_y"])))
            gap_y = max(1, int(round(cell_h * 0.28)))
            c_gap = max(4, int(round(cell_h * 0.85)))
            max_rows = 10
            for i in range(pts):
                exact_r = max(0.5, min(float(max_rows), (float(prof[i]) ** 1.08) * max_rows))
                cnt = max(1, int(math.ceil(exact_r)))
                x0 = int(round(xs[i] - cell_w * 0.5))
                for r_i in range(cnt):
                    vf = r_i / float(max(1, max_rows - 1))
                    is_tip = (r_i == cnt - 1)
                    frac_t = exact_r - math.floor(exact_r)
                    tip_a = max(0.2, frac_t if frac_t > 0.01 else 1.0) if is_tip else 1.0
                    rc = sample_color3_bgr(c1, c_mid, c2, vf)
                    yt = ay - c_gap // 2 - (r_i + 1) * cell_h - r_i * gap_y
                    yb = ay + c_gap // 2 + r_i * (cell_h + gap_y)
                    cv2.rectangle(roi, (x0, yt), (x0 + cell_w, yt + cell_h), lerp_bgr((0, 0, 0), rc, 0.94 * tip_a), -1)
                    cv2.rectangle(roi, (x0, yb), (x0 + cell_w, yb + cell_h), lerp_bgr((0, 0, 0), rc, 0.86 * tip_a), -1)
        elif style == "mirror_needles":
            lw = max(1, int(round(2.7 * sf)))
            max_n_hh = plan["wf_h"] * 0.16
            for i in range(pts):
                cx = xs[i]
                hh = max(int(round(2.2 * sf)), int(round((float(prof[i]) ** 1.08) * max_n_hh)))
                cv2.line(roi, (cx, ay - hh), (cx, ay + hh), lerp_bgr((0, 0, 0), colors[i], 0.42), lw, cv2.LINE_AA)
                mh = int(round(hh * 0.58))
                cv2.line(roi, (cx, ay - mh), (cx, ay + mh), lerp_bgr((0, 0, 0), colors[i], 0.90), lw, cv2.LINE_AA)
                ch = int(round(hh * 0.24))
                if ch >= 2:
                    cv2.line(roi, (cx, ay - ch), (cx, ay + ch), (220, 230, 240), max(1, lw - 1), cv2.LINE_AA)
        elif style == "silk_aura":
            step_x = plan["span_w"] / float(max(1, pts - 1))
            max_s_hh = plan["wf_h"] * 0.18
            for i in range(pts):
                cx = xs[i]
                hh = max(int(round(2.6 * sf)), int(round(float(prof[i]) * max_s_hh)))
                cv2.line(roi, (cx, ay - hh), (cx, ay + hh), lerp_bgr((0, 0, 0), colors[i], 0.28), max(2, int(round(step_x * 1.35))), cv2.LINE_AA)
                mh = int(round(hh * 0.64))
                cv2.line(roi, (cx, ay - mh), (cx, ay + mh), lerp_bgr((0, 0, 0), colors[i], 0.62), max(2, int(round(step_x * 0.95))), cv2.LINE_AA)
                ch = int(round(hh * 0.28))
                if ch >= 2:
                    cv2.line(roi, (cx, ay - ch), (cx, ay + ch), (235, 245, 255), max(1, int(round(step_x * 0.6))), cv2.LINE_AA)
        elif style == "seismic_line":
            step_x = plan["span_w"] / float(max(1, pts))
            bw = max(6, int(round(step_x * 0.58)))
            cap_h = max(3, int(round(bw * 0.15)))
            line_t = max(2, int(round(3.2 * sf)))
            max_b = plan["wf_h"] * 0.16
            for i in range(pts):
                val = float(prof[i])
                bh = max(int(round(4 * sf)), int(round((val ** 1.08) * max_b)))
                cap_gap = max(int(round(5 * sf)), int(round((5.0 + val * 14.0) * sf)))
                x0 = int(round(xs[i] - bw * 0.5))
                col_i = colors[i]
                hi_i = lerp_bgr(col_i, (255, 255, 255), 0.22)
                cv2.rectangle(roi, (x0, ay - line_t // 2 - bh), (x0 + bw, ay - line_t // 2), col_i, -1)
                cv2.rectangle(roi, (x0, ay - line_t // 2 - bh - cap_gap - cap_h), (x0 + bw, ay - line_t // 2 - bh - cap_gap), hi_i, -1)
                rh_b = int(round(bh * 0.88))
                cv2.rectangle(roi, (x0, ay + line_t // 2), (x0 + bw, ay + line_t // 2 + rh_b), lerp_bgr((0, 0, 0), col_i, 0.34), -1)
                cv2.rectangle(roi, (x0, ay + line_t // 2 + rh_b + int(cap_gap * 0.85)), (x0 + bw, ay + line_t // 2 + rh_b + int(cap_gap * 0.85) + cap_h), lerp_bgr((0, 0, 0), col_i, 0.24), -1)
            cv2.line(roi, (int(plan["x_start"]), ay), (int(plan["x_end"]), ay), c_mid, line_t, cv2.LINE_AA)
        elif style in ("bars_3d", "dj_club_eq"):
            dcols = plan["dark_colors"]
            off4 = int(4 * sf)
            cap_off = int(9 * sf)
            cap_r = max(2, bar_w // 3)
            has_cap = (style == "dj_club_eq")
            for i in range(pts):
                cx = xs[i]
                hh = max(min_hh, int(round(prof[i] * max_hh)))
                cv2.line(roi, (cx, ay), (cx, ay - hh), colors[i], bar_w, cv2.LINE_AA)
                cv2.line(roi, (cx, ay + off4), (cx, ay + off4 + int(hh * 0.45)), dcols[i], bar_w, cv2.LINE_AA)
                if has_cap:
                    cv2.circle(roi, (cx, ay - hh - cap_off), cap_r, (255, 255, 255), -1, cv2.LINE_AA)
        elif style == "prism_peaks":
            gap = max(3, int(round(4 * sf)))
            cap_off = int(6 * sf)
            cap_r = max(2, bar_w // 4)
            for i in range(pts):
                cx = xs[i]
                hh = max(min_hh, int(round(prof[i] * max_hh)))
                cv2.line(roi, (cx, ay - gap), (cx, ay - gap - hh), colors[i], bar_w, cv2.LINE_AA)
                cv2.line(roi, (cx, ay + gap), (cx, ay + gap + hh), colors[i], bar_w, cv2.LINE_AA)
                cv2.circle(roi, (cx, ay - gap - hh - cap_off), cap_r, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(roi, (cx, ay + gap + hh + cap_off), cap_r, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            hcols = plan["hi_colors"]
            hi_w = max(1, bar_w // 2)
            for i in range(pts):
                cx = xs[i]
                hh = max(min_hh, int(round(prof[i] * max_hh)))
                cv2.line(roi, (cx, ay - hh), (cx, ay + hh), colors[i], bar_w, cv2.LINE_AA)
                if hh > 8:
                    hh3 = int(hh * 0.3)
                    cv2.line(roi, (cx, ay - hh3), (cx, ay + hh3), hcols[i], hi_w, cv2.LINE_AA)
    elif style == "mesh_ribbon":
        strands = 10
        m_pts = 84
        prof = build_profile_fast(spec_col, m_pts, plan["is_time_mode"], smooth_passes=max(1, min(8, 2 + sb)))
        max_amp = plan["wf_h"] * 0.15
        for s_i in range(strands):
            s_frac = s_i / float(max(1, strands - 1))
            s_phase = (s_frac - 0.5) * math.pi * 0.95
            s_a = 0.65 + 0.32 * (1.0 - abs(s_frac - 0.5))
            for i in range(m_pts):
                u = i / float(max(1, m_pts - 1))
                px = int(round(plan["x_start"] + u * plan["span_w"]))
                val = float(prof[i])
                p_coord = (((time_sec + u * 2.6) / 2.6) * math.pi * 3.0) if plan["anim_mode"] == "recorder" else (u * math.pi * 3.0)
                py = int(round(ay + math.sin(p_coord + s_phase) * (val ** 1.05) * max_amp))
                r = max(1, int(round((1.9 + val * 1.5) * sf)))
                col_m = lerp_bgr((0, 0, 0), sample_color3_bgr(c1, c_mid, c2, u), s_a)
                cv2.circle(roi, (px, py), r, col_m, -1, cv2.LINE_AA)
    elif style == "dot_mountains":
        prof = build_profile_fast(spec_col, pts, plan["is_time_mode"], smooth_passes=max(1, min(8, 2 + sb)))
        max_amp = plan["wf_h"] * 0.175
        for b in range(20):
            bu = (b + 0.5) / 20.0
            bv = float(prof[min(pts - 1, int(round(bu * (pts - 1))))])
            bx = int(round(plan["x_start"] + bu * plan["span_w"]))
            by = int(round(ay + math.sin(b * 2.3) * max_amp * 0.45))
            br = max(3, int(round((11.0 + (b % 4) * 7.0) * sf * (0.8 + bv * 0.45))))
            cv2.circle(roi, (bx, by), br, lerp_bgr((0, 0, 0), sample_color3_bgr(c1, c_mid, c2, bu), 0.14 + bv * 0.18), -1, cv2.LINE_AA)
        cv2.line(roi, (int(plan["x_start"]), ay), (int(plan["x_end"]), ay), lerp_bgr(c_mid, (255, 255, 255), 0.45), max(1, int(round(2.4 * sf))), cv2.LINE_AA)
        w_pts = []
        for i in range(pts):
            u = i / float(max(1, pts - 1))
            val = float(prof[i])
            c_arg = ((time_sec + u * 2.6) * 34.0) if plan["anim_mode"] == "recorder" else (i * 1.55)
            car = math.sin(c_arg) * 0.75 + math.cos(c_arg * 0.5) * 0.25
            w_pts.append([xs[i], int(round(ay + car * (val ** 1.08) * max_amp))])
        for i in range(pts - 1):
            cv2.line(roi, tuple(w_pts[i]), tuple(w_pts[i + 1]), colors[i], max(2, int(round(4.4 * sf))), cv2.LINE_AA)
        cv2.polylines(roi, [np.array(w_pts, dtype=np.int32)], False, (245, 250, 255), max(1, int(round(1.6 * sf))), cv2.LINE_AA)
        for s_i in range(36):
            su = (s_i + 0.3) / 36.0
            sv = float(prof[min(pts - 1, int(round(su * (pts - 1))))])
            sx = int(round(plan["x_start"] + su * plan["span_w"]))
            sy = int(round(ay + math.sin(s_i * 3.7) * max_amp * (0.06 + sv * 0.55)))
            sr = max(1, int(round((1.2 + sv * 2.2) * sf)))
            cv2.circle(roi, (sx, sy), sr, (255, 255, 255), -1, cv2.LINE_AA)
    elif style == "harmonic_waves":
        h_pts = 77
        max_amp = plan["wf_h"] * 0.175
        layers = ((1.0, c1, 0.26, 2.8), (0.76, c_mid, 0.30, 2.4), (0.52, c2, 0.34, 2.0))
        for l_idx, (l_sc, l_col, l_fa, l_lw) in enumerate(layers):
            prof = build_profile_fast(spec_col, h_pts, plan["is_time_mode"], smooth_passes=max(2, min(10, 4 + l_idx + sb)))
            top_p, bot_p = [], []
            for i in range(h_pts):
                u = i / float(max(1, h_pts - 1))
                px = int(round(plan["x_start"] + u * plan["span_w"]))
                amp = max(int(round(1.5 * sf)), int(round(float(prof[i]) * max_amp * l_sc)))
                top_p.append([px, ay - amp])
                bot_p.append([px, ay + amp])
            poly = np.array(top_p + bot_p[::-1], dtype=np.int32)
            fl = np.zeros_like(roi)
            cv2.fillPoly(fl, [poly], l_col)
            roi[:] = cv2.addWeighted(roi, 1.0, fl, l_fa, 0)
            hi = lerp_bgr(l_col, (255, 255, 255), 0.22)
            cv2.polylines(roi, [np.array(top_p, dtype=np.int32)], False, hi, max(1, int(round(l_lw * sf))), cv2.LINE_AA)
            cv2.polylines(roi, [np.array(bot_p, dtype=np.int32)], False, hi, max(1, int(round(l_lw * sf))), cv2.LINE_AA)
    elif style == "triple_sine":
        t_pts = 85
        max_amp = plan["wf_h"] * 0.16
        ribbons = ((1.5, 1.0, c1, 3.4), (2.5, 0.82, c_mid, 2.8), (3.5, 0.66, c2, 2.4))
        prof = build_profile_fast(spec_col, t_pts, plan["is_time_mode"], smooth_passes=max(2, min(10, 4 + sb)))
        for cyc, mult, r_col, r_lw in ribbons:
            pos_p, neg_p = [], []
            for i in range(t_pts):
                u = i / float(max(1, t_pts - 1))
                px = int(round(plan["x_start"] + u * plan["span_w"]))
                car = math.cos(((time_sec + u * 2.6) / 2.6) * math.pi * 2.0 * cyc) if plan["anim_mode"] == "recorder" else math.cos(abs(u - 0.5) * 2.0 * math.pi * cyc)
                dy = int(round(car * float(prof[i]) * max_amp * mult))
                pos_p.append([px, ay + dy])
                neg_p.append([px, ay - dy])
            cv2.polylines(roi, [np.array(pos_p, dtype=np.int32)], False, r_col, max(2, int(round(r_lw * sf))), cv2.LINE_AA)
            cv2.polylines(roi, [np.array(neg_p, dtype=np.int32)], False, lerp_bgr(r_col, (255, 255, 255), 0.25), max(1, int(round(r_lw * 0.72 * sf))), cv2.LINE_AA)
    elif style == "orbital_silk_ring":
        n_ring = 96
        sp = max(1, min(10, 6 + sb))
        prof = build_profile_fast(spec_col, n_ring, plan["is_time_mode"], smooth_passes=sp)
        base_rx = min(plan["w"], plan["h"]) * 0.24 * plan["scale_x"]
        base_ry = min(plan["w"], plan["h"]) * 0.24 * plan["scale_y"]
        max_disp = min(plan["w"], plan["h"]) * 0.085 * ((plan["scale_x"] + plan["scale_y"]) * 0.5)
        ax = plan["ax"]
        outer_p, mid_p, inner_p = [], [], []
        for i in range(n_ring):
            frac = i / float(n_ring)
            ang = frac * math.pi * 2.0 - math.pi * 0.5
            ca, sa = math.cos(ang), math.sin(ang)
            mod = (0.85 + 0.15 * math.sin(frac * math.pi * 6.0 + time_sec * 4.5)) if plan["anim_mode"] == "recorder" else 1.0
            d = float(prof[i]) * max_disp * mod
            outer_p.append([int(round(ax + ca * (base_rx + d))), int(round(ay + sa * (base_ry + d)))])
            mid_p.append([int(round(ax + ca * (base_rx + d * 0.35))), int(round(ay + sa * (base_ry + d * 0.35)))])
            inner_p.append([int(round(ax + ca * max(8.0, base_rx - d * 0.55))), int(round(ay + sa * max(8.0, base_ry - d * 0.55)))])
        cv2.polylines(roi, [np.array(inner_p, dtype=np.int32)], True, c2, max(1, int(round(2.4 * sf))), cv2.LINE_AA)
        cv2.polylines(roi, [np.array(mid_p, dtype=np.int32)], True, lerp_bgr(c_mid, (255, 255, 255), 0.55), max(1, int(round(1.9 * sf))), cv2.LINE_AA)
        for i in range(n_ring):
            u = i / float(n_ring)
            col = sample_color3_bgr(c1, c_mid, c2, u)
            cv2.line(roi, tuple(outer_p[i]), tuple(outer_p[(i + 1) % n_ring]), col, max(2, int(round(4.0 * sf))), cv2.LINE_AA)
    elif style == "silk_ribbon_flow":
        sp_base = max(1, min(10, 5 + sb))
        layer_defs = [
            (1.0, 1.5, c1, 0.24, 2.8),
            (0.82, 2.0, c_mid, 0.26, 2.3),
            (0.62, 2.5, c2, 0.30, 1.9),
            (0.42, 3.0, lerp_bgr(c1, (255, 255, 255), 0.55), 0.28, 1.5),
        ]
        u_vec = np.linspace(0.0, 1.0, pts, dtype=np.float32)
        for l_idx, (l_scale, cycles, col, fill_a, lw) in enumerate(layer_defs):
            prof = build_profile_fast(spec_col, pts, plan["is_time_mode"], smooth_passes=max(1, sp_base - (l_idx // 2)))
            if plan["anim_mode"] == "recorder":
                br = 0.78 + 0.22 * np.sin(((time_sec + u_vec * 2.6) / 2.6) * math.pi * 2.0 * cycles + l_idx * 0.9)
            else:
                br = 0.80 + 0.20 * np.cos(np.abs(u_vec - 0.5) * math.pi * 2.0 * cycles * 0.5 + l_idx * 0.6)
            amps = np.maximum(int(round(2 * sf)), np.round(prof * max_hh * 1.1 * l_scale * br).astype(np.int32))
            top_pts = [[xs[i], int(ay - amps[i])] for i in range(pts)]
            bot_pts = [[xs[i], int(ay + amps[i])] for i in range(pts)]
            poly = np.array(top_pts + bot_pts[::-1], dtype=np.int32)
            fl = np.zeros_like(roi)
            cv2.fillPoly(fl, [poly], col)
            roi[:] = cv2.addWeighted(roi, 1.0, fl, fill_a, 0)
            st_col = lerp_bgr(col, (255, 255, 255), 0.28)
            th = max(1, int(round(lw * sf)))
            cv2.polylines(roi, [np.array(top_pts, dtype=np.int32)], False, st_col, th, cv2.LINE_AA)
            cv2.polylines(roi, [np.array(bot_pts, dtype=np.int32)], False, st_col, th, cv2.LINE_AA)
        cv2.line(roi, (int(plan["x_start"]), ay), (int(plan["x_end"]), ay), (245, 250, 255), max(1, int(round(2.0 * sf))), cv2.LINE_AA)
    elif style == "velvet_nebula":
        lobes = 29
        sp = max(2, min(10, 6 + sb))
        prof = build_profile_fast(spec_col, lobes, plan["is_time_mode"], smooth_passes=sp)
        layer = np.zeros_like(roi)
        for i in range(lobes):
            u = i / float(max(1, lobes - 1))
            val = float(prof[i])
            cx = int(round(plan["x_start"] + u * plan["span_w"]))
            col = sample_color3_bgr(c1, c_mid, c2, u) if plan["is_time_mode"] else sample_color3_bgr(c2, c_mid, c1, 1.0 - abs(u - 0.5) * 2.0)
            rad = max(8, int(round((plan["span_w"] / lobes) * (0.95 + val * 1.15))))
            y_off = int(round(val * max_hh * 0.45))
            c_soft = tuple(int(ch * (0.28 + val * 0.35)) for ch in col)
            cv2.circle(layer, (cx, ay - y_off), rad, c_soft, -1, cv2.LINE_AA)
            cv2.circle(layer, (cx, ay + int(y_off * 0.7)), max(6, int(rad * 0.8)), c_soft, -1, cv2.LINE_AA)
        blurred = cv2.GaussianBlur(layer, (0, 0), max(3.0, 14.0 * sf))
        roi[:] = cv2.add(roi, blurred)
        cv2.line(roi, (int(plan["x_start"]), ay), (int(plan["x_end"]), ay), (245, 250, 255), max(1, int(round(2.2 * sf))), cv2.LINE_AA)
    elif style == "liquid_pearls":
        beads = 43
        sp = max(1, min(10, 5 + sb))
        prof = build_profile_fast(spec_col, beads, plan["is_time_mode"], smooth_passes=sp)
        up_pts, dn_pts = [], []
        for i in range(beads):
            u = i / float(max(1, beads - 1))
            cx = int(round(plan["x_start"] + u * plan["span_w"]))
            carrier = (0.55 + 0.45 * math.sin(((time_sec + u * 2.6) / 2.6) * math.pi * 10.0)) if plan["anim_mode"] == "recorder" else (0.72 + 0.28 * math.cos(abs(u - 0.5) * math.pi * 5.0))
            amp = max(int(round(2.5 * sf)), int(round(float(prof[i]) * max_hh * carrier)))
            up_pts.append([cx, ay - amp])
            dn_pts.append([cx, ay + amp])
        cv2.polylines(roi, [np.array(up_pts, dtype=np.int32)], False, lerp_bgr(c_mid, (0, 0, 0), 0.45), max(1, int(round(1.8 * sf))), cv2.LINE_AA)
        cv2.polylines(roi, [np.array(dn_pts, dtype=np.int32)], False, lerp_bgr(c_mid, (0, 0, 0), 0.45), max(1, int(round(1.8 * sf))), cv2.LINE_AA)
        for i in range(beads):
            u = i / float(max(1, beads - 1))
            val = float(prof[i])
            col = sample_color3_bgr(c1, c_mid, c2, u) if plan["is_time_mode"] else sample_color3_bgr(c2, c_mid, c1, 1.0 - abs(u - 0.5) * 2.0)
            r = max(2, int(round((2.2 + val * 5.2) * sf)))
            for pt in (up_pts[i], dn_pts[i]):
                cv2.circle(roi, (pt[0], pt[1]), r, lerp_bgr(col, (255, 255, 255), 0.35), -1, cv2.LINE_AA)
                cv2.circle(roi, (pt[0], pt[1]), max(1, int(r * 0.38)), (255, 255, 255), -1, cv2.LINE_AA)
    elif style == "3d_horizon_wave":
        cols, rows = 30, 16
        prof = build_profile_fast(spec_col, cols, plan["is_time_mode"], smooth_passes=max(1, min(8, 3 + sb)))
        avg_e = float(np.mean(prof))
        wf_sx, wf_sy = plan["scale_x"], plan["scale_y"]
        fov = min(plan["w"], plan["h"]) * 0.56 * ((wf_sx + wf_sy) * 0.5)
        scroll = (time_sec * (1.15 if plan["anim_mode"] == "recorder" else 0.72)) % 1.0
        u_arr = np.linspace(0.0, 1.0, cols, dtype=np.float32)
        grid = []
        for r in range(rows):
            z = 1.05 + (r + (1.0 - scroll)) * 0.28
            fade = max(0.08, min(1.0, 1.0 - (z - 1.05) / 4.8))
            sc = fov / z
            row_pts = []
            for c_idx in range(cols):
                u = float(u_arr[c_idx])
                x3 = (u - 0.5) * 4.4 * wf_sx
                ripple = math.sin(u * math.pi * 4.0 - r * 0.55 + time_sec * 2.8) * 0.14
                spec_h = float(prof[c_idx]) * (0.55 + 0.65 * fade) * 1.12 * wf_sy
                y3 = 0.52 - spec_h - ripple * (0.35 + avg_e * 0.65)
                row_pts.append([int(round(plan["ax"] + x3 * sc)), int(round(ay + y3 * sc))])
            grid.append((fade, row_pts))
        for r in range(rows - 1, -1, -1):
            fade, row_pts = grid[r]
            col_r = lerp_bgr((0, 0, 0), sample_color3_bgr(c2, c_mid, c1, fade), min(0.96, 0.22 + fade * 0.82))
            cv2.polylines(roi, [np.array(row_pts, dtype=np.int32)], False, col_r, max(1, int(round((1.1 + fade * 2.6) * sf))), cv2.LINE_AA)
            if r < rows - 1:
                _, next_pts = grid[r + 1]
                for c_idx in range(0, cols, 2):
                    cv2.line(roi, tuple(row_pts[c_idx]), tuple(next_pts[c_idx]), col_r, max(1, int(round((0.8 + fade * 1.4) * sf))), cv2.LINE_AA)
        hy = int(round(ay - min(plan["w"], plan["h"]) * 0.04 * wf_sy))
        cv2.line(roi, (int(plan["x_start"]), hy), (int(plan["x_end"]), hy), lerp_bgr((0, 0, 0), c1, min(0.95, 0.55 + avg_e * 0.35)), max(1, int(round(2.0 * sf))), cv2.LINE_AA)
    elif style == "3d_chrome_torus":
        segs = 132
        prof = build_profile_fast(spec_col, segs, plan["is_time_mode"], smooth_passes=max(2, min(10, 5 + sb)))
        avg_e = float(np.mean(prof))
        wf_sx, wf_sy = plan["scale_x"], plan["scale_y"]
        fov = min(plan["w"], plan["h"]) * 0.52
        ay_r = time_sec * 0.85
        ax_r = 0.42 * math.sin(time_sec * 0.6)
        cy, sy = math.cos(ay_r), math.sin(ay_r)
        cx, sx = math.cos(ax_r), math.sin(ax_r)
        nodes = []
        for i in range(segs):
            u = i / float(segs)
            t_a = u * math.pi * 2.0
            val = float(prof[i])
            rad = (0.58 + 0.22 * math.cos(2.0 * t_a + time_sec * 1.4)) * (0.82 + val * 0.42 + avg_e * 0.16)
            x0 = rad * math.cos(3.0 * t_a) * wf_sx
            y0 = rad * math.sin(3.0 * t_a) * wf_sy
            z0 = 0.34 * math.sin(2.0 * t_a - time_sec * 1.1)
            xr = x0 * cy + z0 * sy
            zr = -x0 * sy + z0 * cy
            yr = y0 * cx - zr * sx
            z2 = y0 * sx + zr * cx + 2.35
            sc = fov / max(0.6, z2)
            nodes.append((int(round(plan["ax"] + xr * sc)), int(round(ay + yr * sc)), z2, u, val))
        for i in sorted(range(segs), key=lambda k: -nodes[k][2]):
            a = nodes[i]
            b = nodes[(i + 1) % segs]
            dt = max(0.08, min(1.0, (3.2 - a[2]) / 1.75))
            col_s = lerp_bgr((0, 0, 0), sample_color3_bgr(c1, c_mid, c2, (a[3] + time_sec * 0.12) % 1.0), 0.26 + 0.72 * dt)
            cv2.line(roi, (a[0], a[1]), (b[0], b[1]), col_s, max(2, int(round((5.2 + a[4] * 9.5) * dt * sf))), cv2.LINE_AA)
            cv2.line(roi, (a[0], a[1]), (b[0], b[1]), lerp_bgr((0, 0, 0), (255, 255, 255), 0.2 + 0.65 * dt), max(1, int(round((1.6 + a[4] * 2.2) * dt * sf))), cv2.LINE_AA)
    elif style == "3d_aurora_ribbons":
        n_lay = 5
        rp = 76
        prof = build_profile_fast(spec_col, rp, plan["is_time_mode"], smooth_passes=max(2, min(10, 6 + sb)))
        max_h3 = plan["wf_h"] * 0.19
        for li in range(n_lay - 1, -1, -1):
            lf = li / float(max(1, n_lay - 1))
            dsc = 1.0 - lf * 0.26
            y_off = (lf - 0.5) * max_h3 * 0.72
            rpts = []
            for i in range(rp):
                u = i / float(max(1, rp - 1))
                px = plan["ax"] + (u - 0.5) * plan["span_w"] * dsc
                p_idx = int(round((u + lf * 0.08) * (rp - 1))) % rp
                wv = math.sin(u * math.pi * 2.8 + time_sec * 1.9 + li * 0.85) * 0.22 + math.cos(u * math.pi * 5.0 - time_sec * 1.2 + li * 1.3) * 0.11
                py = ay + y_off - (float(prof[p_idx]) * max_h3 * (0.95 - lf * 0.18) + wv * max_h3 * 0.65)
                rpts.append([int(round(px)), int(round(py))])
            pts_arr = np.array(rpts, dtype=np.int32)
            col_l = sample_color3_bgr(c1, c_mid, c2, lf)
            cv2.polylines(roi, [pts_arr], False, lerp_bgr((0, 0, 0), col_l, 0.28 + (1.0 - lf) * 0.36), max(4, int(round((14.0 - lf * 2.1) * sf))), cv2.LINE_AA)
            cv2.polylines(roi, [pts_arr], False, lerp_bgr((0, 0, 0), col_l, 0.65 + (1.0 - lf) * 0.30), max(2, int(round((4.2 - lf * 0.55) * sf))), cv2.LINE_AA)
            cv2.polylines(roi, [pts_arr], False, lerp_bgr((0, 0, 0), (255, 255, 255), 0.72 - lf * 0.12), max(1, int(round(1.5 * sf))), cv2.LINE_AA)
    elif style == "3d_particle_tunnel":
        n_rings = 9
        prof = build_profile_fast(spec_col, 32, plan["is_time_mode"], smooth_passes=max(2, min(10, 7 + sb)))
        avg_e = float(np.mean(prof))
        base_r = min(plan["w"], plan["h"]) * 0.34
        travel = (time_sec * (0.42 + avg_e * 0.28)) % 1.0
        segs = 72
        for r in range(n_rings - 1, -1, -1):
            depth = (r + (1.0 - travel)) / float(n_rings)
            inv = 1.0 - depth
            sc = 0.20 + (inv ** 1.5) * 1.18
            smooth_p = 0.92 + avg_e * 0.26 * (inv ** 0.7)
            rx = base_r * sc * plan["scale_x"] * smooth_p
            ry = base_r * sc * plan["scale_y"] * smooth_p
            col_base = sample_color3_bgr(c2, c_mid, c1, inv)
            rpts = []
            for s_i in range(segs):
                ang = (s_i / float(segs)) * math.pi * 2.0
                breath = 1.0 + avg_e * 0.035 * math.cos(ang * 2.0 - time_sec * 1.6 + r * 0.5)
                rpts.append([int(round(plan["ax"] + math.cos(ang) * rx * breath)), int(round(ay + math.sin(ang) * ry * breath))])
            pts_arr = np.array(rpts, dtype=np.int32)
            cv2.polylines(roi, [pts_arr], True, lerp_bgr((0, 0, 0), col_base, min(0.45, 0.08 + inv * 0.30)), max(3, int(round((4.5 + inv * 10.5) * sf))), cv2.LINE_AA)
            cv2.polylines(roi, [pts_arr], True, lerp_bgr((0, 0, 0), lerp_bgr(col_base, (255, 255, 255), 0.35), min(0.95, 0.16 + inv * 0.78)), max(1, int(round((1.4 + inv * 3.0) * sf))), cv2.LINE_AA)
            dot_r = max(1, int(round((1.3 + inv * 3.0) * sf)))
            dot_c = lerp_bgr(col_base, (255, 255, 255), 0.55)
            for p_i in range(12):
                ang = (p_i / 12.0) * math.pi * 2.0 + r * 0.52 - time_sec * 0.35
                cv2.circle(roi, (int(round(plan["ax"] + math.cos(ang) * rx * 1.12)), int(round(ay + math.sin(ang) * ry * 1.12))), dot_r, dot_c, -1, cv2.LINE_AA)
    elif style == "3d_prism_gyro":
        n_rings = 4
        segs = 72
        prof = build_profile_fast(spec_col, segs, plan["is_time_mode"], smooth_passes=max(2, min(10, 5 + sb)))
        avg_e = float(np.mean(prof))
        fov = min(plan["w"], plan["h"]) * 0.54
        disp = int(round((2.2 + avg_e * 5.0) * sf))
        for ri in range(n_rings):
            rf = ri / float(max(1, n_rings - 1))
            rad = (0.46 + ri * 0.16) * (0.9 + avg_e * 0.22)
            ax_r = time_sec * (0.9 if ri % 2 == 0 else -0.75) + ri * 0.68
            ay_r = time_sec * (0.65 if ri < 2 else -1.05) + ri * 1.05
            cx, sx = math.cos(ax_r), math.sin(ax_r)
            cy, sy = math.cos(ay_r), math.sin(ay_r)
            rpts = []
            for i in range(segs):
                ang = (i / float(segs)) * math.pi * 2.0
                rm = rad * (1.0 + float(prof[i]) * 0.22)
                x0 = math.cos(ang) * rm * plan["scale_x"]
                y0 = math.sin(ang) * rm * plan["scale_y"]
                y1, z1 = y0 * cx, y0 * sx
                x2 = x0 * cy + z1 * sy
                z2 = -x0 * sy + z1 * cy + 2.35
                sc = fov / max(0.7, z2)
                rpts.append([int(round(plan["ax"] + x2 * sc)), int(round(ay + y1 * sc))])
            pts_arr = np.array(rpts, dtype=np.int32)
            thk = max(2, int(round((4.2 - ri * 0.45) * sf)))
            cv2.polylines(roi, [pts_arr + np.array([-disp, 0], dtype=np.int32)], True, lerp_bgr((0, 0, 0), c1, 0.36), thk, cv2.LINE_AA)
            cv2.polylines(roi, [pts_arr + np.array([disp, 0], dtype=np.int32)], True, lerp_bgr((0, 0, 0), c2, 0.36), thk, cv2.LINE_AA)
            cv2.polylines(roi, [pts_arr], True, sample_color3_bgr(c1, c_mid, c2, rf), thk, cv2.LINE_AA)
            cv2.polylines(roi, [pts_arr], True, (255, 255, 255), max(1, int(round(1.5 * sf))), cv2.LINE_AA)
    elif style == "3d_spectrum_city":
        rows, cols = 4, 22
        prof = build_profile_fast(spec_col, cols, plan["is_time_mode"], smooth_passes=max(1, min(8, 2 + sb)))
        max_h3 = plan["wf_h"] * 0.22
        for r in range(rows - 1, -1, -1):
            rf = r / float(max(1, rows - 1))
            rsc = 1.0 - rf * 0.26
            ry = ay - rf * max_h3 * 0.44 + max_h3 * 0.36
            rw = plan["span_w"] * rsc
            cw = rw / float(cols)
            bw = max(3, int(round(cw * 0.62)))
            sx0 = plan["ax"] - rw * 0.5
            dx = max(2, int(round(bw * 0.28)))
            dy = max(2, int(round(bw * 0.22)))
            a_row = 1.0 - rf * 0.48
            for c_i in range(cols):
                u = c_i / float(max(1, cols - 1))
                val = max(0.06, float(prof[max(0, c_i - (r % 2))]) * (0.98 - rf * 0.2))
                bh = max(int(round(4 * sf)), int(round(val * max_h3 * rsc)))
                bx = int(round(sx0 + c_i * cw + (cw - bw) * 0.5))
                bt = int(round(ry - bh))
                by = int(round(ry))
                col_c = sample_color3_bgr(c1, c_mid, c2, u)
                cv2.rectangle(roi, (bx, bt), (bx + bw, by), lerp_bgr((0, 0, 0), col_c, a_row * 0.85), -1, cv2.LINE_AA)
                s_pts = np.array([[bx + bw, bt], [bx + bw + dx, bt - dy], [bx + bw + dx, by - dy], [bx + bw, by]], dtype=np.int32)
                t_pts = np.array([[bx, bt], [bx + dx, bt - dy], [bx + bw + dx, bt - dy], [bx + bw, bt]], dtype=np.int32)
                cv2.fillPoly(roi, [s_pts], lerp_bgr((0, 0, 0), col_c, a_row * 0.42), cv2.LINE_AA)
                cv2.fillPoly(roi, [t_pts], lerp_bgr((0, 0, 0), lerp_bgr(col_c, (255, 255, 255), 0.42), a_row), cv2.LINE_AA)
    elif style in ("liquid_glass_wave", "cinematic_horizon"):
        sp = max(2, min(10, 7 + sb))
        prof = build_profile_fast(spec_col, pts, plan["is_time_mode"], smooth_passes=sp)
        u_vec = np.linspace(0.0, 1.0, pts, dtype=np.float32)
        if style == "liquid_glass_wave" and plan["anim_mode"] == "recorder":
            prof = prof * (0.84 + 0.16 * np.sin(((time_sec + u_vec * 2.6) / 2.6) * math.pi * 6.0))
        bot_ratio = 0.50 if style == "liquid_glass_wave" else 0.62
        amps = np.maximum(int(round(2 * sf)), np.round(prof * max_hh * 1.12).astype(np.int32))
        top_pts = [[xs[i], int(ay - amps[i])] for i in range(pts)]
        bot_pts = [[xs[i], int(ay + int(round(amps[i] * bot_ratio)))] for i in range(pts)]
        poly = np.array(top_pts + bot_pts[::-1], dtype=np.int32)
        fl = np.zeros_like(roi)
        cv2.fillPoly(fl, [poly], lerp_bgr(c1, c_mid, 0.45))
        roi[:] = cv2.addWeighted(roi, 1.0, fl, 0.40 if style == "liquid_glass_wave" else 0.32, 0)
        if style == "cinematic_horizon":
            for i in range(2, pts - 2, 4):
                if prof[i] < 0.25:
                    continue
                fh = int(round(float(prof[i]) * max_hh * 1.18))
                cv2.line(roi, (xs[i], ay - fh), (xs[i], ay + int(fh * 0.72)), lerp_bgr(colors[i], (255, 255, 255), 0.35), max(1, int(round(1.8 * sf))), cv2.LINE_AA)
        for i in range(pts - 1):
            cv2.line(roi, tuple(top_pts[i]), tuple(top_pts[i + 1]), colors[i], max(2, int(round((4.0 if style == "liquid_glass_wave" else 2.5) * sf))), cv2.LINE_AA)
        if style == "liquid_glass_wave":
            cv2.polylines(roi, [np.array(top_pts, dtype=np.int32)], False, (255, 255, 255), max(1, int(round(1.7 * sf))), cv2.LINE_AA)
        cv2.line(roi, (int(plan["x_start"]), ay), (int(plan["x_end"]), ay), (255, 255, 255), max(1, int(round((1.5 if style == "liquid_glass_wave" else 3.4) * sf))), cv2.LINE_AA)
    elif plan["is_osc_time"]:
        sp = max(0, min(10, 2 + sb))
        prof = build_profile_fast(spec_col, pts, True, smooth_passes=sp)
        cv2.line(roi, (int(plan["x_start"]), ay), (int(plan["x_end"]), ay), plan["axis_col"], max(1, int(round(1.5 * sf))), cv2.LINE_AA)
        u_vec = np.linspace(0.0, 1.0, pts, dtype=np.float32)
        if plan["anim_mode"] == "recorder":
            phase = (time_sec + u_vec * 2.6) * (math.pi * 2.0 * 8.2)
        else:
            phase = u_vec * (math.pi * 2.0 * (2.6 * 8.2))
        ys = np.round(ay + np.sin(phase) * np.maximum(0.03, prof) * max_hh).astype(np.int32)
        thick = max(2, int(round(3.4 * sf)))
        for i in range(pts - 1):
            cv2.line(roi, (xs[i], int(ys[i])), (xs[i + 1], int(ys[i + 1])), colors[i], thick, cv2.LINE_AA)
    else:
        sp = max(1, min(10, 4 + sb))
        prof = build_profile_fast(spec_col, pts, plan["is_time_mode"], smooth_passes=sp)
        bot_ratio = 0.55 if style == "dj_pulse_horizon" else 1.0
        min_amp = max(2, int(round(2 * sf)))
        amps = np.maximum(min_amp, np.round(prof * max_hh).astype(np.int32))
        top_ys = ay - amps
        bot_ys = ay + np.round(amps * bot_ratio).astype(np.int32)
        top_pts = [[xs[i], int(top_ys[i])] for i in range(pts)]
        bot_pts = [[xs[i], int(bot_ys[i])] for i in range(pts)]
        poly = np.array(top_pts + bot_pts[::-1], dtype=np.int32)
        fill_col = tuple(int(c * 0.38) for c in plan["fill_col"])
        cv2.fillPoly(roi, [poly], fill_col)
        t_top = max(2, int(round(3.4 * sf)))
        t_bot = max(2, int(round(2.8 * sf)))
        for i in range(pts - 1):
            cv2.line(roi, (xs[i], int(top_ys[i])), (xs[i + 1], int(top_ys[i + 1])), colors[i], t_top, cv2.LINE_AA)
            cv2.line(roi, (xs[i], int(bot_ys[i])), (xs[i + 1], int(bot_ys[i + 1])), colors[i], t_bot, cv2.LINE_AA)
        cv2.line(roi, (int(plan["x_start"]), ay), (int(plan["x_end"]), ay), (245, 250, 255), max(1, int(round(2.0 * sf))), cv2.LINE_AA)


def draw_waveform_roi(spec_col, plan, time_sec, trail_specs=None):
    roi = np.zeros((plan["roi_h"], plan["w"], 3), dtype=np.uint8)
    if not plan["show"]:
        return roi

    trail_amt = plan.get("trail_amount", 0.4)
    if trail_amt > 0.02 and trail_specs:
        for t_spec, t_sec, base_a in trail_specs:
            a = min(0.45, max(0.0, float(base_a) * float(trail_amt)))
            if a <= 0.015:
                continue
            tr_buf = np.zeros_like(roi)
            _draw_waveform_pass(tr_buf, t_spec, plan, t_sec)
            roi = cv2.addWeighted(roi, 1.0, tr_buf, a, 0)

    _draw_waveform_pass(roi, spec_col, plan, time_sec)
    return roi


DRIVE_RENDER_DIR = "/content/drive/MyDrive/MixImage_3D_Renders"
DRIVE_OVERLAY_DIR = "/content/drive/MyDrive/MixImage_3D_Overlays"


def _is_drive_mounted():
    return os.path.isdir("/content/drive/MyDrive")


def _detect_ass_filter():
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-filters"],
            stderr=subprocess.STDOUT,
            text=True,
        )
        return " ass " in out
    except Exception:
        return False


HAS_ASS_FILTER = _detect_ass_filter()


def _parse_ffprobe_rate(rate_str):
    try:
        if not rate_str or rate_str == "0/0":
            return 0.0
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else 0.0
        return float(rate_str)
    except Exception:
        return 0.0


def _probe_video_meta(media_path):
    """Returns (duration_sec, src_fps) via ffprobe, or (0.0, 0.0) on failure."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=avg_frame_rate,r_frame_rate,duration,nb_frames:format=duration",
                "-of", "json",
                media_path,
            ],
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        info = json.loads(out.decode("utf-8", errors="ignore"))
        streams = info.get("streams") or []
        st = streams[0] if streams else {}
        fmt = info.get("format") or {}
        dur = 0.0
        for cand in (st.get("duration"), fmt.get("duration")):
            try:
                v = float(cand)
                if math.isfinite(v) and v > 0.05:
                    dur = v
                    break
            except Exception:
                pass
        avg_fps = _parse_ffprobe_rate(str(st.get("avg_frame_rate") or ""))
        r_fps = _parse_ffprobe_rate(str(st.get("r_frame_rate") or ""))
        nb_frames = 0
        try:
            nb_frames = int(st.get("nb_frames") or 0)
        except Exception:
            nb_frames = 0
        src_fps = 0.0
        if math.isfinite(avg_fps) and 1.0 <= avg_fps <= 240.0:
            src_fps = avg_fps
        elif nb_frames > 1 and dur > 0.2:
            est = nb_frames / dur
            if 1.0 <= est <= 240.0:
                src_fps = est
        elif math.isfinite(r_fps) and 1.0 <= r_fps <= 240.0:
            src_fps = r_fps
        return dur, src_fps
    except Exception:
        return 0.0, 0.0


def _read_exact(stream, n_bytes):
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf) if len(buf) == n_bytes else b""


def _build_video_fit_vf(target_w, target_h, fit_mode, decode_fps, speed=1.0, is_overlay=False):
    spd = max(0.25, min(4.0, float(speed)))
    if abs(spd - 1.0) > 0.005:
        pts_vf = f"setpts=(PTS-STARTPTS)/{spd:.6f}"
    else:
        pts_vf = "setpts=PTS-STARTPTS"
    fps_str = f"{float(max(1.0, decode_fps)):.6f}".rstrip("0").rstrip(".") or "60"
    fps_vf = f"fps={fps_str}"

    if is_overlay:
        if fit_mode == "cover":
            scale_vf = (
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=bilinear,"
                f"crop={target_w}:{target_h},setsar=1"
            )
        else:
            scale_vf = (
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags=bilinear,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
            )
        return f"{pts_vf},{fps_vf},{scale_vf}", fps_str

    if fit_mode == "cover":
        scale_vf = (
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={target_w}:{target_h},setsar=1"
        )
        return f"{pts_vf},{fps_vf},{scale_vf}", fps_str

    if fit_mode == "blur_pad":
        vf = (
            f"{pts_vf},{fps_vf},split[a][b];"
            f"[a]scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={target_w}:{target_h},boxblur=16:2,lutrgb=r=val*0.45:g=val*0.45:b=val*0.45[bg];"
            f"[b]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags=bilinear[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
        return vf, fps_str

    inner_w = max(2, (int(round(target_w * 0.88)) // 2) * 2)
    inner_h = max(2, (int(round(target_h * 0.88)) // 2) * 2)
    scale_vf = (
        f"scale={inner_w}:{inner_h}:force_original_aspect_ratio=decrease:flags=bilinear,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=#080c12,setsar=1"
    )
    return f"{pts_vf},{fps_vf},{scale_vf}", fps_str


class _VideoFrameSource:
    """
    Full-FPS video frame provider without RAM frame-rate crushing:
    - Short loops (<= ~7-12s) cache 1 cycle in RAM at full output FPS (60/30fps) for zero-overhead repeat & ping-pong.
    - Long / full-song videos (e.g. 3-10 min @ 60fps = 14,000+ frames) stream on-the-fly directly from an FFmpeg
      CFR pipe at FULL 60.00 FPS using ~100 MB RAM (zero frame drops, zero 7.7fps slideshow, exact 1.000x speed).
    - Long ping-pong loops use a temporary disk-backed np.memmap in work_dir for random reverse access.
    """
    def __init__(
        self,
        media_path,
        work_dir,
        target_w,
        target_h,
        fit_mode,
        out_fps,
        total_out_frames,
        loop_mode="repeat",
        speed=1.0,
        cfg_dur=0.0,
        is_overlay=False,
        ov_scale=1.0,
    ):
        self.media_path = media_path
        self.work_dir = work_dir
        self.w = target_w
        self.h = target_h
        self.fit_mode = fit_mode
        self.out_fps = float(max(1, out_fps))
        self.total_out_frames = int(max(1, total_out_frames))
        self.loop_mode = str(loop_mode or "repeat")
        self.speed = max(0.25, min(4.0, float(speed)))
        self.is_overlay = bool(is_overlay)
        self.ov_scale = float(ov_scale)
        self.need_ov_scale = self.is_overlay and abs(self.ov_scale - 1.0) > 0.01
        self.frame_bytes = self.w * self.h * 3

        probe_dur, probe_fps = _probe_video_meta(media_path)
        self.src_dur = probe_dur if (math.isfinite(probe_dur) and 0.1 < probe_dur < 7200.0) else (
            cfg_dur if (math.isfinite(cfg_dur) and 0.1 < cfg_dur < 7200.0) else 0.0
        )
        self.orig_fps = probe_fps if (1.0 <= probe_fps <= 240.0) else self.out_fps
        self.eff_fps = self.out_fps
        self.eff_cycle_dur = (self.src_dur / self.speed) if self.src_dur > 0.1 else 0.0
        est_cycle_frames = int(math.ceil(self.eff_cycle_dur * self.out_fps)) if self.eff_cycle_dur > 0 else 999999

        self.mode = "none"
        self.frames = []
        self.mmap = None
        self.mmap_len = 0
        self.fps_ratio = 1.0
        self.proc = None
        self.pass_frames = 0
        self.prefetched = None
        self.last_frame = None
        self.fb_cap = None
        self.fb_pos = 0.0
        self.fb_step = 1.0
        self.has_frames = False

        ram_budget = (0.75 if self.is_overlay else 1.75) * (1024 ** 3)
        max_ram_frames = max(120, min(480, int(ram_budget // max(1, self.frame_bytes))))

        # 1) Try short-loop RAM cache at FULL out_fps when cycle fits comfortably
        if 0 < est_cycle_frames <= max_ram_frames:
            if self._try_init_ram(max_ram_frames + 30):
                return

        # 2) If ping-pong actually needs reverse playback on a longer clip, use disk memmap
        if self.loop_mode == "pingpong" and self.total_out_frames > max(1, est_cycle_frames) and self.work_dir:
            if self._try_init_memmap():
                return

        # 3) Default for all long/full-length videos: live full-FPS streaming FFmpeg pipe (~100 MB RAM!)
        if self._try_init_stream():
            return

        # 4) Fallback to OpenCV streaming if FFmpeg failed on exotic container
        self._try_init_opencv_fallback()

    def _spawn_ffmpeg(self, decode_fps):
        vf, fps_str = _build_video_fit_vf(
            self.w, self.h, self.fit_mode, decode_fps, speed=self.speed, is_overlay=self.is_overlay
        )
        return subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", self.media_path,
                "-an", "-sn", "-dn",
                "-vf", vf,
                "-r", fps_str,
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=max(self.frame_bytes * 6, 12 * 1024 * 1024),
        )

    def _close_proc(self, p):
        if p is None:
            return
        try:
            if p.stdout:
                p.stdout.close()
        except Exception:
            pass
        try:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=3)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    def _decode_one_from_proc(self, p):
        if p is None or p.stdout is None:
            return None
        raw = _read_exact(p.stdout, self.frame_bytes)
        if not raw:
            return None
        frm = np.frombuffer(raw, dtype=np.uint8).reshape((self.h, self.w, 3)).copy()
        if self.need_ov_scale:
            frm = _fit_overlay_to_canvas(frm, self.w, self.h, "center", self.ov_scale)
        return frm

    def _try_init_ram(self, cap_limit):
        p = None
        buf_list = []
        eof_hit = False
        try:
            p = self._spawn_ffmpeg(self.out_fps)
            while len(buf_list) < cap_limit:
                frm = self._decode_one_from_proc(p)
                if frm is None:
                    eof_hit = True
                    break
                buf_list.append(frm)
            if not eof_hit and p is not None:
                # Probe one more byte to check if it ended right at cap_limit
                extra = self._decode_one_from_proc(p)
                if extra is None:
                    eof_hit = True
        except Exception:
            buf_list = []
            eof_hit = False
        finally:
            self._close_proc(p)

        if eof_hit and len(buf_list) > 0:
            self.frames = buf_list
            self.mode = "ram"
            self.eff_fps = self.out_fps
            self.fps_ratio = 1.0
            if self.eff_cycle_dur > 0.1:
                est_eff = len(buf_list) / self.eff_cycle_dur
                if 1.0 <= est_eff <= 240.0:
                    self.eff_fps = est_eff
                    self.fps_ratio = est_eff / self.out_fps
            self.has_frames = True
            return True
        return False

    def _try_init_memmap(self):
        disk_budget = (3.0 if self.is_overlay else 7.5) * (1024 ** 3)
        max_disk_frames = max(300, min(2400, int(disk_budget // max(1, self.frame_bytes))))
        mm_fps = self.out_fps
        if self.eff_cycle_dur > 0.2 and (self.eff_cycle_dur * mm_fps) > max_disk_frames:
            mm_fps = max(15.0, (max_disk_frames - 2) / self.eff_cycle_dur)
        mm_path = os.path.join(self.work_dir, "ov_loop.mmap" if self.is_overlay else "vid_loop.mmap")
        p = None
        written = 0
        try:
            p = self._spawn_ffmpeg(mm_fps)
            with open(mm_path, "wb") as mf:
                while written < max_disk_frames:
                    frm = self._decode_one_from_proc(p)
                    if frm is None:
                        break
                    mf.write(memoryview(frm).cast("B"))
                    written += 1
        except Exception:
            written = 0
        finally:
            self._close_proc(p)

        if written > 0 and os.path.exists(mm_path):
            self.mmap = np.memmap(mm_path, dtype=np.uint8, mode="r", shape=(written, self.h, self.w, 3))
            self.mmap_len = written
            self.mode = "memmap"
            self.eff_fps = (written / self.eff_cycle_dur) if (self.eff_cycle_dur > 0.1 and written < max_disk_frames) else mm_fps
            self.fps_ratio = self.eff_fps / self.out_fps
            self.has_frames = True
            return True
        return False

    def _try_init_stream(self):
        try:
            self.proc = self._spawn_ffmpeg(self.out_fps)
            first = self._decode_one_from_proc(self.proc)
            if first is not None:
                self.prefetched = first
                self.last_frame = first
                self.pass_frames = 1
                self.mode = "stream"
                self.eff_fps = self.out_fps
                self.fps_ratio = 1.0
                self.has_frames = True
                return True
        except Exception as exc:
            print("FFmpeg stream init warning:", exc)
        self._close_proc(self.proc)
        self.proc = None
        return False

    def _try_init_opencv_fallback(self):
        cap = cv2.VideoCapture(self.media_path)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        ok, frm = cap.read()
        if not ok or frm is None:
            cap.release()
            return False
        fitted = (
            _fit_overlay_to_canvas(frm, self.w, self.h, self.fit_mode, self.ov_scale)
            if self.is_overlay
            else fit_frame_to_canvas(frm, self.w, self.h, self.fit_mode)
        )
        src_fps = raw_fps if (math.isfinite(raw_fps) and 1.0 <= raw_fps <= 240.0) else self.out_fps
        self.fb_cap = cap
        self.orig_fps = src_fps
        self.eff_fps = src_fps
        self.fb_step = (src_fps / self.out_fps) * self.speed
        self.fb_pos = 0.0
        self.last_frame = fitted
        self.mode = "opencv_stream"
        self.has_frames = True
        return True

    def _index_cached(self, fi, n):
        scaled = fi * self.fps_ratio
        if self.loop_mode == "pingpong" and n > 1:
            cycle = (n - 1) * 2
            pos = scaled % cycle
            return min(n - 1, max(0, int(round(pos if pos <= (n - 1) else cycle - pos))))
        return int(scaled) % n

    def _next_stream_frame(self):
        if self.prefetched is not None:
            frm = self.prefetched
            self.prefetched = None
            return frm
        frm = self._decode_one_from_proc(self.proc)
        if frm is not None:
            self.pass_frames += 1
            self.last_frame = frm
            return frm
        # Reached EOF -> restart FFmpeg pipe seamlessly from 0.0s for repeat loop
        had_frames = self.pass_frames > 0
        self._close_proc(self.proc)
        self.proc = None
        self.pass_frames = 0
        if had_frames:
            try:
                self.proc = self._spawn_ffmpeg(self.out_fps)
                frm2 = self._decode_one_from_proc(self.proc)
                if frm2 is not None:
                    self.pass_frames = 1
                    self.last_frame = frm2
                    return frm2
            except Exception:
                pass
            self._close_proc(self.proc)
            self.proc = None
        return self.last_frame if self.last_frame is not None else np.zeros((self.h, self.w, 3), dtype=np.uint8)

    def _next_opencv_frame(self):
        out = self.last_frame
        next_pos = self.fb_pos + self.fb_step
        adv = int(next_pos) - int(self.fb_pos)
        self.fb_pos = next_pos
        for _ in range(max(0, adv)):
            ok, frm = self.fb_cap.read()
            if not ok or frm is None:
                self.fb_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frm = self.fb_cap.read()
            if ok and frm is not None:
                self.last_frame = (
                    _fit_overlay_to_canvas(frm, self.w, self.h, self.fit_mode, self.ov_scale)
                    if self.is_overlay
                    else fit_frame_to_canvas(frm, self.w, self.h, self.fit_mode)
                )
        return out if out is not None else np.zeros((self.h, self.w, 3), dtype=np.uint8)

    def get_batch(self, frame_ids):
        if self.mode == "ram":
            n = len(self.frames)
            return np.stack([self.frames[self._index_cached(fi, n)] for fi in frame_ids], axis=0)
        if self.mode == "memmap":
            n = self.mmap_len
            return np.stack([np.asarray(self.mmap[self._index_cached(fi, n)]) for fi in frame_ids], axis=0)
        if self.mode == "stream":
            return np.stack([self._next_stream_frame() for _ in frame_ids], axis=0)
        if self.mode == "opencv_stream":
            return np.stack([self._next_opencv_frame() for _ in frame_ids], axis=0)
        return np.zeros((len(frame_ids), self.h, self.w, 3), dtype=np.uint8)

    def summary_str(self, label="VideoLoop"):
        cached_n = len(self.frames) if self.mode == "ram" else (self.mmap_len if self.mode == "memmap" else self.total_out_frames)
        return (
            f"[{label}] engine={self.mode} | frames={cached_n} | dur={self.src_dur:.2f}s | "
            f"orig_fps={self.orig_fps:.2f} -> eff_fps={self.eff_fps:.2f} | out_fps={int(self.out_fps)} | "
            f"speed={self.speed:.2f}x | mode={self.loop_mode}"
        )

    def close(self):
        self._close_proc(self.proc)
        self.proc = None
        if self.fb_cap is not None:
            try:
                self.fb_cap.release()
            except Exception:
                pass
            self.fb_cap = None
        self.mmap = None
        self.frames = []


def _fit_overlay_to_canvas(frm, w, h, ov_fit="cover", ov_scale=1.0):
    sh, sw = frm.shape[:2]
    if sw <= 0 or sh <= 0:
        return np.zeros((h, w, 3), dtype=np.uint8)
    base_s = (max(w / sw, h / sh) if ov_fit == "cover" else min(w / sw, h / sh)) * max(0.5, min(2.0, float(ov_scale)))
    nw = max(2, int(round(sw * base_s)))
    nh = max(2, int(round(sh * base_s)))
    resized = cv2.resize(frm, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    dx = (w - nw) // 2
    dy = (h - nh) // 2
    sx0 = max(0, -dx)
    sy0 = max(0, -dy)
    tx0 = max(0, dx)
    ty0 = max(0, dy)
    cw = min(nw - sx0, w - tx0)
    ch = min(nh - sy0, h - ty0)
    if cw > 0 and ch > 0:
        out[ty0:ty0 + ch, tx0:tx0 + cw] = resized[sy0:sy0 + ch, sx0:sx0 + cw]
    return out


def composite_frame_cpu(src_frame, roi, bass_val, onset_flux, bass_intensity, plan, progress, ov_frame=None, ov_mode="screen", ov_opacity=0.0):
    h, w = src_frame.shape[:2]
    raw_punch = min(1.0, max(0.0, float(bass_val) * 0.58 + float(onset_flux) * 0.42))
    smooth_p = raw_punch * raw_punch * (3.0 - 2.0 * raw_punch)
    zoom = 1.0 + (smooth_p ** 1.4) * 0.048 * float(bass_intensity) if bass_intensity > 0.001 and raw_punch > 0.02 else 1.0
    if zoom > 1.0005:
        crop_w = max(2, int(round(w / zoom)))
        crop_h = max(2, int(round(h / zoom)))
        x0 = (w - crop_w) // 2
        y0 = (h - crop_h) // 2
        frame = cv2.resize(src_frame[y0:y0 + crop_h, x0:x0 + crop_w], (w, h), interpolation=cv2.INTER_LINEAR)
        if smooth_p > 0.10:
            bloom_a = min(0.22, (smooth_p ** 2.2) * 0.28 * float(bass_intensity))
            if bloom_a > 0.005:
                frame = cv2.addWeighted(frame, 1.0 + bloom_a, frame, 0.0, 0)
    else:
        frame = src_frame.copy()

    if ov_frame is not None and ov_opacity > 0.005:
        if ov_mode == "lighter":
            frame = cv2.add(frame, np.clip(ov_frame.astype(np.float32) * ov_opacity, 0, 255).astype(np.uint8))
        else:
            bg_f = frame.astype(np.float32) / 255.0
            fg_f = (ov_frame.astype(np.float32) / 255.0) * float(ov_opacity)
            frame = np.clip((1.0 - (1.0 - bg_f) * (1.0 - fg_f)) * 255.0, 0, 255).astype(np.uint8)

    if not plan["show"] or roi is None:
        return frame

    opacity = plan["opacity"]
    ry0, ry1, rh = plan["roi_y0"], plan["roi_y1"], plan["roi_h"]
    if plan["anim_mode"] == "timeline":
        ph_x = max(0, min(w, int(round(plan["x_start"] + min(1.0, max(0.0, progress)) * plan["span_w"]))))
        played_roi = roi.copy()
        if ph_x < w:
            played_roi[:, ph_x:] = 0
        edge_w = max(8, int(round(plan["span_w"] * 0.025)))
        x0_e = max(0, ph_x - edge_w)
        if ph_x > x0_e:
            sl = played_roi[:, x0_e:ph_x]
            mask = (sl.max(axis=2, keepdims=True) > 12)
            ramp = np.linspace(0.0, 0.85, ph_x - x0_e, dtype=np.float32)[None, :, None]
            bright = np.clip(sl.astype(np.float32) + (255.0 - sl.astype(np.float32)) * ramp, 0, 255).astype(np.uint8)
            played_roi[:, x0_e:ph_x] = np.where(mask, bright, sl)
        # Apply 2-stage neon bloom strictly to played left side; keep unplayed right side as crisp 24% silhouette
        sw, sh = max(32, w // 4), max(16, rh // 4)
        tw, th = max(16, w // 10), max(8, rh // 10)
        med = cv2.resize(cv2.resize(played_roi, (sw, sh), interpolation=cv2.INTER_LINEAR), (w, rh), interpolation=cv2.INTER_LINEAR)
        wide = cv2.resize(cv2.resize(med, (tw, th), interpolation=cv2.INTER_LINEAR), (w, rh), interpolation=cv2.INTER_LINEAR)
        glow_mult = plan.get("glow_intensity", 1.0)
        glow = cv2.addWeighted(played_roi, min(1.0, 0.92 * opacity), med, min(1.0, 0.62 * opacity * glow_mult), 0)
        glow = cv2.addWeighted(glow, 1.0, wide, min(1.0, 0.88 * opacity * glow_mult), 0)
        if ph_x < w:
            glow[:, ph_x:] = np.clip(glow[:, ph_x:].astype(np.uint16) + (roi[:, ph_x:].astype(np.uint16) * int(round(62 * opacity)) >> 8), 0, 255).astype(np.uint8)
        frame[ry0:ry1] = cv2.add(frame[ry0:ry1], glow)
        return frame

    glow_mult = plan.get("glow_intensity", 1.0)
    sw, sh = max(32, w // 4), max(16, rh // 4)
    tw, th = max(16, w // 10), max(8, rh // 10)
    med = cv2.resize(cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR), (w, rh), interpolation=cv2.INTER_LINEAR)
    wide = cv2.resize(cv2.resize(med, (tw, th), interpolation=cv2.INTER_LINEAR), (w, rh), interpolation=cv2.INTER_LINEAR)
    glow = cv2.addWeighted(roi, min(1.0, 0.92 * opacity), med, min(1.0, 0.62 * opacity * glow_mult), 0)
    glow = cv2.addWeighted(glow, 1.0, wide, min(1.0, 0.88 * opacity * glow_mult), 0)
    frame[ry0:ry1] = cv2.add(frame[ry0:ry1], glow)
    return frame


def run_render_job(job_id, work_dir, media_path, audio_path, cfg, overlay_path=None, subtitle_path=None):
    out_mp4 = os.path.join(work_dir, "output.mp4")
    proc = None
    loop_source = None
    ov_source = None
    writer_q = None
    writer_err = [None]
    try:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "analyzing"
            JOBS[job_id]["message"] = f"กำลังวิเคราะห์เสียงบน {GPU_NAME}..."
            JOBS[job_id]["progress"] = 6

        w = max(2, (int(cfg.get("width", 1920)) // 2) * 2)
        h = max(2, (int(cfg.get("height", 1080)) // 2) * 2)
        fps = int(cfg.get("fps", 60))
        duration_sec = float(cfg.get("durationSec", 16.0))
        fit_mode = str(cfg.get("fitMode", "cover"))
        bass_intensity = float(cfg.get("bassIntensity", 1.0))
        media_type = str(cfg.get("mediaType", "image"))
        loop_mode = str(cfg.get("videoLoopMode", "repeat"))
        video_speed = float(cfg.get("videoSpeed", 1.0))
        plan = prepare_waveform_plan(w, h, cfg)
        anim_mode = plan["anim_mode"]

        bass_env, bass_onset_flux, amp_env, mel_frames = analyze_audio(audio_path, fps, duration_sec, n_bars=64)
        total_frames = len(bass_env)

        base_img = None
        if media_type == "video":
            cfg_vid_dur = float(cfg.get("videoDuration") or 0.0)
            loop_source = _VideoFrameSource(
                media_path,
                work_dir,
                w,
                h,
                fit_mode,
                fps,
                total_frames,
                loop_mode=loop_mode,
                speed=video_speed,
                cfg_dur=cfg_vid_dur,
                is_overlay=False,
            )
            if not loop_source.has_frames:
                loop_source.close()
                loop_source = None
                base_img = np.zeros((h, w, 3), dtype=np.uint8)
            else:
                print(loop_source.summary_str("VideoLoop"))
        else:
            raw_img = cv2.imread(media_path, cv2.IMREAD_COLOR)
            if raw_img is None:
                raise RuntimeError("อ่านไฟล์รูปภาพบน Colab ไม่สำเร็จ")
            base_img = fit_frame_to_canvas(raw_img, w, h, fit_mode)

        ov_mode = str(cfg.get("overlayBlendMode", "screen"))
        ov_opacity = min(1.0, max(0.0, float(cfg.get("overlayOpacity", 0.0))))
        ov_scale = float(cfg.get("overlayScale", 1.0))
        ov_speed = float(cfg.get("overlaySpeed", 1.0))
        ov_loop_mode = str(cfg.get("overlayLoopMode", "repeat"))
        ov_fit_mode = str(cfg.get("overlayFitMode", "cover"))
        if overlay_path and os.path.exists(overlay_path) and ov_opacity > 0.005:
            cfg_ov_dur = float(cfg.get("overlayVideoDuration") or 0.0)
            ov_source = _VideoFrameSource(
                overlay_path,
                work_dir,
                w,
                h,
                ov_fit_mode,
                fps,
                total_frames,
                loop_mode=ov_loop_mode,
                speed=ov_speed,
                cfg_dur=cfg_ov_dur,
                is_overlay=True,
                ov_scale=ov_scale,
            )
            if not ov_source.has_frames:
                ov_source.close()
                ov_source = None
            else:
                print(ov_source.summary_str("OverlayLoop"))

        with JOBS_LOCK:
            if JOBS[job_id]["cancel_event"].is_set():
                JOBS[job_id]["status"] = "cancelled"
                return
            JOBS[job_id]["status"] = "rendering"
            JOBS[job_id]["totalFrames"] = total_frames
            mode_tag = "CUDA+NVENC" if (HAS_CUDA and VIDEO_ENCODER == "h264_nvenc") else ("CUDA+x264" if HAS_CUDA else VIDEO_ENCODER)
            loop_tag = (
                f" · ลูป {loop_source.orig_fps:.0f}→{loop_source.eff_fps:.0f}fps ({video_speed:.2g}x)"
                if loop_source is not None
                else ""
            )
            JOBS[job_id]["message"] = f"กำลังเรนเดอร์ Turbo ({mode_tag}{loop_tag}) บน {GPU_NAME}..."

        use_cuda_batch = HAS_CUDA and torch is not None
        input_pix_fmt = "nv12" if use_cuda_batch else "bgr24"

        ffmpeg_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", input_pix_fmt, "-r", str(fps),
            "-i", "-",
            "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0",
        ]
        if subtitle_path and os.path.exists(subtitle_path) and HAS_ASS_FILTER:
            esc_sub = subtitle_path.replace("\\\\", "/").replace(":", "\\\\:")
            if os.path.isdir("/usr/local/share/fonts/miximage"):
                ffmpeg_cmd += ["-vf", f"ass={esc_sub}:fontsdir=/usr/local/share/fonts/miximage"]
            else:
                ffmpeg_cmd += ["-vf", f"ass={esc_sub}"]
        if VIDEO_ENCODER == "h264_nvenc":
            is_hi_px = (w * h) > 1_300_000
            target_br = "5M" if is_hi_px else "3.5M"
            max_br = "8M" if is_hi_px else "5.5M"
            ffmpeg_cmd += [
                "-c:v", "h264_nvenc", "-preset", "p1",
                "-rc", "vbr", "-cq", "23", "-b:v", target_br, "-maxrate", max_br, "-bufsize", "10M",
                "-pix_fmt", "yuv420p",
            ]
        else:
            ffmpeg_cmd += [
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-threads", "0", "-pix_fmt", "yuv420p",
            ]
        ffmpeg_cmd += ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out_mp4]

        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, bufsize=64 * 1024 * 1024)

        # Async background writer so GPU rendering overlaps 100% with FFmpeg NVENC pipe I/O
        writer_q = queue.Queue(maxsize=3)

        def pipe_writer():
            try:
                while True:
                    chunk = writer_q.get()
                    if chunk is None:
                        break
                    proc.stdin.write(memoryview(chunk).cast("B"))
            except Exception as exc:
                writer_err[0] = exc

        wt = threading.Thread(target=pipe_writer, daemon=True)
        wt.start()

        t_start = time.time()
        window_frames = max(12.0, fps * 2.6)
        timeline_col = None
        if anim_mode == "timeline":
            n_amp = max(1, len(amp_env))
            b_sz = max(1.0, n_amp / 64.0)
            tl_vals = np.zeros(64, dtype=np.float32)
            for bi in range(64):
                s0 = int(bi * b_sz)
                s1 = min(n_amp, max(s0 + 1, int(math.ceil((bi + 1) * b_sz))))
                seg = amp_env[s0:s1]
                tl_vals[bi] = float(seg.mean() * 0.5 + seg.max() * 0.5) if len(seg) > 0 else 0.0
            tl_min, tl_max = float(tl_vals.min()), float(tl_vals.max())
            if (tl_max - tl_min) > 0.04:
                tl_vals = np.clip(0.14 + (((tl_vals - tl_min) / (tl_max - tl_min)) ** 1.15) * 0.80, 0.0, 1.0)
            timeline_col = tl_vals.astype(np.float32)

        amp_indices = np.arange(len(amp_env))
        u_rec = np.linspace(0.0, 1.0, 64)
        max_amp_idx = max(0, len(amp_env) - 1)
        tl_sym_band_idx = np.clip(
            np.round(np.abs(u_rec - 0.5) * 2.0 * (mel_frames.shape[0] - 1) * 0.9).astype(np.int32),
            0,
            mel_frames.shape[0] - 1,
        )

        def get_spec_col(f_idx):
            if anim_mode == "recorder":
                sf_arr = f_idx + u_rec * window_frames
                base_vals = np.interp(np.clip(sf_arr, 0, max_amp_idx), amp_indices, amp_env)
                over = np.clip((sf_arr - max_amp_idx) / max(1.0, window_frames * 0.15), 0.0, 1.0)
                return np.where(sf_arr > max_amp_idx, base_vals * (1.0 - over), base_vals).astype(np.float32)
            if anim_mode == "timeline":
                # Modulate the ENTIRE Timeline waveform live with real full-band RMS + symmetric Mel energy
                # (Strictly NO bass_env injection — bass stays dedicated to background image punch!)
                live_amp = float(amp_env[min(max_amp_idx, f_idx)])
                live_band = mel_frames[tl_sym_band_idx, min(mel_frames.shape[1] - 1, f_idx)]
                rhythm_mod = 0.20 + 0.64 * live_amp + 0.34 * live_band
                return np.clip(timeline_col * rhythm_mod, 0.0, 1.0).astype(np.float32)
            return mel_frames[:, f_idx]

        # Choose batch size safely for VRAM (24 frames @ 1080p FP16 uses ~1.2 GB VRAM -> fits T4/L4/G4/A100)
        batch_size = 24 if (w * h <= 1920 * 1080) else 12
        max_workers = min(8, max(2, os.cpu_count() or 4))

        # Pre-upload static base image to GPU VRAM once
        base_gpu = None
        if use_cuda_batch:
            device = torch.device("cuda")
            if loop_source is None:
                base_gpu = torch.from_numpy(base_img).to(device=device, dtype=torch.float16).permute(2, 0, 1).unsqueeze(0).contiguous()

        ry0, ry1, rh = plan["roi_y0"], plan["roi_y1"], plan["roi_h"]
        roi_sw, roi_sh = max(64, w // 4), max(16, rh // 4)
        roi_tw, roi_th = max(32, w // 10), max(8, rh // 10)
        opacity = plan["opacity"]
        glow_mult = plan.get("glow_intensity", 1.0)
        trail_amt = plan.get("trail_amount", 0.4)
        show_wf = plan["show"]
        lag_far_f = max(1, int(round(0.066 * fps)))
        lag_near_f = max(1, int(round(0.033 * fps)))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for b_start in range(0, total_frames, batch_size):
                if writer_err[0] is not None:
                    raise writer_err[0]
                with JOBS_LOCK:
                    if JOBS[job_id]["cancel_event"].is_set():
                        JOBS[job_id]["status"] = "cancelled"
                        writer_q.put(None)
                        proc.kill()
                        return

                b_end = min(total_frames, b_start + batch_size)
                cur_b = b_end - b_start
                frame_ids = list(range(b_start, b_end))

                # Step 1: Multi-thread ROI waveform rendering with deterministic ghost trails
                if show_wf:
                    def _render_roi_one(fi):
                        ts = None
                        if trail_amt > 0.02:
                            fi_far = max(0, fi - lag_far_f)
                            fi_near = max(0, fi - lag_near_f)
                            ts = [
                                (get_spec_col(fi_far), fi_far / max(1, fps), 0.16),
                                (get_spec_col(fi_near), fi_near / max(1, fps), 0.30),
                            ]
                        return draw_waveform_roi(get_spec_col(fi), plan, fi / max(1, fps), trail_specs=ts)

                    rois = list(pool.map(_render_roi_one, frame_ids))
                    roi_stack = np.stack(rois, axis=0)
                else:
                    roi_stack = None

                src_batch = loop_source.get_batch(frame_ids) if loop_source is not None else None
                ov_batch = ov_source.get_batch(frame_ids) if (ov_source is not None and ov_opacity > 0.005) else None

                # Step 2: CUDA GPU Batch Zoom + 2-Stage Glow + Composite (or multi-thread CPU fallback)
                if use_cuda_batch:
                    with torch.inference_mode():
                        if src_batch is not None:
                            src_t = torch.from_numpy(src_batch).to(device=device, dtype=torch.float16, non_blocking=True).permute(0, 3, 1, 2)
                        else:
                            src_t = base_gpu.expand(cur_b, -1, -1, -1)

                        raw_punch = np.clip(
                            bass_env[b_start:b_end] * 0.58 + bass_onset_flux[b_start:b_end] * 0.42,
                            0.0,
                            1.0,
                        )
                        smooth_p = raw_punch * raw_punch * (3.0 - 2.0 * raw_punch)
                        if bass_intensity > 0.001 and np.any(raw_punch > 0.02):
                            zooms = np.where(raw_punch > 0.02, 1.0 + (smooth_p ** 1.4) * 0.048 * bass_intensity, 1.0).astype(np.float32)
                            if np.any(zooms > 1.0005):
                                inv_z = 1.0 / zooms
                                theta = np.zeros((cur_b, 2, 3), dtype=np.float32)
                                theta[:, 0, 0] = inv_z
                                theta[:, 1, 1] = inv_z
                                theta_t = torch.from_numpy(theta).to(device=device, dtype=torch.float16)
                                grid = F.affine_grid(theta_t, (cur_b, 3, h, w), align_corners=False)
                                out_t = F.grid_sample(src_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
                            else:
                                out_t = src_t.clone()
                            bloom_a = np.where(smooth_p > 0.10, np.minimum(0.22, (smooth_p ** 2.2) * 0.28 * bass_intensity), 0.0).astype(np.float32)
                            if np.any(bloom_a > 0.005):
                                gain_t = torch.from_numpy(1.0 + bloom_a).to(device=device, dtype=torch.float16).view(cur_b, 1, 1, 1)
                                out_t = out_t * gain_t
                        else:
                            out_t = src_t.clone()

                        # Optional 3D Overlay Loop blending (Screen / Add) right under live audio waveform
                        if ov_batch is not None:
                            ov_t = torch.from_numpy(ov_batch).to(device=device, dtype=torch.float16, non_blocking=True).permute(0, 3, 1, 2)
                            if ov_mode == "lighter":
                                out_t = out_t + ov_t * ov_opacity
                            else:
                                out_t = 255.0 - ((255.0 - torch.clamp(out_t, 0.0, 255.0)) * (255.0 - ov_t * ov_opacity)) / 255.0

                        if show_wf and roi_stack is not None:
                            roi_t = torch.from_numpy(roi_stack).to(device=device, dtype=torch.float16, non_blocking=True).permute(0, 3, 1, 2)
                            if anim_mode == "timeline":
                                # Two-pass Timeline bloom: crisp 24% frosted silhouette right of playhead,
                                # blazing 100% neon + 2-stage bloom + subtle leading edge left of playhead!
                                x_cols = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w)
                                ph_xs = torch.tensor(
                                    [max(0.0, min(float(w), plan["x_start"] + (fi / max(1, total_frames - 1)) * plan["span_w"])) for fi in frame_ids],
                                    device=device, dtype=torch.float32
                                ).view(cur_b, 1, 1, 1)
                                played_mask = (x_cols < ph_xs).to(torch.float16)
                                unplayed_mask = 1.0 - played_mask

                                played_t = roi_t * played_mask
                                edge_w = max(8.0, float(plan["span_w"]) * 0.025)
                                edge_ramp = (torch.clamp((x_cols - (ph_xs - edge_w)) / edge_w, 0.0, 1.0) * 0.85).to(torch.float16) * played_mask
                                pix_on = (played_t.amax(dim=1, keepdim=True) > 12.0).to(torch.float16)
                                played_t = played_t + (255.0 - played_t) * edge_ramp * pix_on

                                med = F.interpolate(
                                    F.interpolate(played_t, size=(roi_sh, roi_sw), mode="bilinear", align_corners=False),
                                    size=(rh, w), mode="bilinear", align_corners=False,
                                )
                                wide = F.interpolate(
                                    F.interpolate(med, size=(roi_th, roi_tw), mode="bilinear", align_corners=False),
                                    size=(rh, w), mode="bilinear", align_corners=False,
                                )
                                out_t[:, :, ry0:ry1, :] = (
                                    out_t[:, :, ry0:ry1, :]
                                    + roi_t * unplayed_mask * (0.24 * opacity)
                                    + played_t * min(1.0, 0.92 * opacity)
                                    + med * min(1.0, 0.62 * opacity * glow_mult)
                                    + wide * min(1.0, 0.88 * opacity * glow_mult)
                                )
                            else:
                                med = F.interpolate(
                                    F.interpolate(roi_t, size=(roi_sh, roi_sw), mode="bilinear", align_corners=False),
                                    size=(rh, w), mode="bilinear", align_corners=False,
                                )
                                wide = F.interpolate(
                                    F.interpolate(med, size=(roi_th, roi_tw), mode="bilinear", align_corners=False),
                                    size=(rh, w), mode="bilinear", align_corners=False,
                                )
                                out_t[:, :, ry0:ry1, :] = (
                                    out_t[:, :, ry0:ry1, :]
                                    + roi_t * min(1.0, 0.92 * opacity)
                                    + med * min(1.0, 0.62 * opacity * glow_mult)
                                    + wide * min(1.0, 0.88 * opacity * glow_mult)
                                )

                        # Direct GPU BGR -> NV12 (BT.601 TV range): cuts GPU->CPU & pipe I/O by 50% and eliminates CPU swscale!
                        out_t = torch.clamp(out_t, 0.0, 255.0)
                        b_ch = out_t[:, 0, :, :]
                        g_ch = out_t[:, 1, :, :]
                        r_ch = out_t[:, 2, :, :]
                        y_pl = torch.clamp(0.256788 * r_ch + 0.504129 * g_ch + 0.097906 * b_ch + 16.0, 16.0, 235.0).to(torch.uint8)
                        half_t = F.avg_pool2d(out_t, 2, 2)
                        b2 = half_t[:, 0, :, :]
                        g2 = half_t[:, 1, :, :]
                        r2 = half_t[:, 2, :, :]
                        u_pl = torch.clamp(-0.148223 * r2 - 0.290993 * g2 + 0.439216 * b2 + 128.0, 16.0, 240.0).to(torch.uint8)
                        v_pl = torch.clamp(0.439216 * r2 - 0.367788 * g2 - 0.071427 * b2 + 128.0, 16.0, 240.0).to(torch.uint8)
                        uv_pl = torch.stack((u_pl, v_pl), dim=-1).reshape(cur_b, h // 2, w)
                        out_u8 = torch.cat((y_pl, uv_pl), dim=1).contiguous().cpu().numpy()
                else:
                    def _cpu_one(k):
                        fi = frame_ids[k]
                        src_f = src_batch[k] if src_batch is not None else base_img
                        ov_f = ov_batch[k] if ov_batch is not None else None
                        return composite_frame_cpu(
                            src_f,
                            roi_stack[k] if roi_stack is not None else None,
                            bass_env[fi],
                            bass_onset_flux[fi],
                            bass_intensity,
                            plan,
                            fi / max(1, total_frames - 1),
                            ov_frame=ov_f,
                            ov_mode=ov_mode,
                            ov_opacity=ov_opacity,
                        )
                    out_u8 = np.stack(list(pool.map(_cpu_one, range(cur_b))), axis=0)

                writer_q.put(out_u8)

                elapsed = max(0.05, time.time() - t_start)
                rfps = b_end / elapsed
                eta = max(0.0, (total_frames - b_end) / max(1.0, rfps))
                pct = min(96, int(8 + (b_end / total_frames) * 88))
                with JOBS_LOCK:
                    JOBS[job_id].update({
                        "progress": pct,
                        "frame": b_end,
                        "renderFps": round(rfps, 1),
                        "etaSec": round(eta, 1),
                        "message": f"Colab {GPU_NAME} ({VIDEO_ENCODER}) · เฟรม {b_end:,}/{total_frames:,} · {rfps:.0f} fps · เหลือ ~{int(eta)} วิ",
                    })

        writer_q.put(None)
        wt.join()
        if writer_err[0] is not None:
            raise writer_err[0]

        with JOBS_LOCK:
            JOBS[job_id]["progress"] = 97
            JOBS[job_id]["message"] = f"กำลังปิดไฟล์ MP4 บน {GPU_NAME}..."

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0 or not os.path.exists(out_mp4):
            raise RuntimeError(f"FFmpeg จบการทำงานผิดพลาด (code={rc})")

        file_size = os.path.getsize(out_mp4)
        drive_saved = False
        drive_path = ""
        if cfg.get("saveToDrive") and _is_drive_mounted():
            try:
                os.makedirs(DRIVE_RENDER_DIR, exist_ok=True)
                raw_name = os.path.basename(str(cfg.get("outputFileName") or f"miximage_{job_id}.mp4"))
                if not raw_name.lower().endswith(".mp4"):
                    raw_name += ".mp4"
                safe_name = re.sub(r'[<>:"/\\\\|?*\\x00-\\x1f]', "_", raw_name).strip(" .") or f"miximage_{job_id}.mp4"
                drive_path = os.path.join(DRIVE_RENDER_DIR, safe_name)
                shutil.copy2(out_mp4, drive_path)
                drive_saved = True
            except Exception as dexc:
                print("Drive save warning:", dexc)

        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["progress"] = 100
            JOBS[job_id]["output_path"] = out_mp4
            JOBS[job_id]["fileSize"] = file_size
            JOBS[job_id]["driveSaved"] = drive_saved
            JOBS[job_id]["drivePath"] = drive_path
            JOBS[job_id]["finishedAt"] = time.time()
            JOBS[job_id]["message"] = (
                f"เรนเดอร์เสร็จและเซฟตรงลง Google Drive แล้ว ({drive_path})"
                if drive_saved
                else f"เรนเดอร์เสร็จแล้วบน {GPU_NAME}!"
            )
    except Exception as exc:
        if writer_q is not None:
            try:
                writer_q.put_nowait(None)
            except Exception:
                pass
        if proc and proc.poll() is None:
            proc.kill()
        with JOBS_LOCK:
            if job_id in JOBS and JOBS[job_id]["status"] != "cancelled":
                JOBS[job_id]["status"] = "error"
                JOBS[job_id]["error"] = str(exc)
    finally:
        if loop_source is not None:
            try:
                loop_source.close()
            except Exception:
                pass
        if ov_source is not None:
            try:
                ov_source.close()
            except Exception:
                pass
        if HAS_CUDA and torch is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


SUBTITLE_AI_READY = False
SHUTDOWN_REQUESTED = False


@app.get("/health")
def health():
    with JOBS_LOCK:
        active = sum(1 for j in JOBS.values() if j["status"] in ("queued", "analyzing", "rendering"))
    return {
        "ok": True,
        "version": SERVER_VERSION,
        "gpu": GPU_NAME,
        "encoder": VIDEO_ENCODER,
        "cuda": HAS_CUDA,
        "driveMounted": _is_drive_mounted(),
        "driveRenderDir": DRIVE_RENDER_DIR,
        "activeJobs": active,
        "subtitleAi": SUBTITLE_AI_READY,
    }


@app.post("/shutdown")
def shutdown_runtime():
    global SHUTDOWN_REQUESTED
    SHUTDOWN_REQUESTED = True
    def _trigger_stop():
        time.sleep(0.5)
        # Terminate active tunnel first so Cell 1 main thread unblocks and calls runtime.unassign() cleanly
        subprocess.run(["pkill", "-f", "cloudflared"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-f", "nokey@localhost.run"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(4.0)
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception:
            pass
        time.sleep(2.0)
        os._exit(0)
    threading.Thread(target=_trigger_stop, daemon=True).start()
    return {"ok": True, "message": "Colab GPU runtime shutting down and unassigning..."}


@app.post("/render/start")
async def start_render(
    media: UploadFile = File(...),
    audio: UploadFile = File(...),
    config: str = Form(...),
    overlay: UploadFile = File(default=None),
    subtitle: UploadFile = File(default=None),
):
    try:
        cfg = json.loads(config)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config JSON: {exc}")

    job_id = uuid.uuid4().hex[:12]
    work_dir = tempfile.mkdtemp(prefix=f"miximage_{job_id}_")
    media_ext = Path(media.filename or "media.png").suffix or ".png"
    audio_ext = Path(audio.filename or "audio.wav").suffix or ".wav"
    media_path = os.path.join(work_dir, f"media{media_ext}")
    audio_path = os.path.join(work_dir, f"audio{audio_ext}")

    with open(media_path, "wb") as f:
        shutil.copyfileobj(media.file, f)
    with open(audio_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    overlay_path = None
    if overlay is not None and overlay.filename:
        ov_ext = Path(overlay.filename).suffix or ".mp4"
        overlay_path = os.path.join(work_dir, f"overlay{ov_ext}")
        with open(overlay_path, "wb") as f:
            shutil.copyfileobj(overlay.file, f)

    subtitle_path = None
    if subtitle is not None and subtitle.filename:
        subtitle_path = os.path.join(work_dir, "subtitles.ass")
        with open(subtitle_path, "wb") as f:
            shutil.copyfileobj(subtitle.file, f)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "jobId": job_id,
            "status": "queued",
            "progress": 5,
            "frame": 0,
            "totalFrames": 0,
            "renderFps": 0,
            "etaSec": 0,
            "fileSize": 0,
            "driveSaved": False,
            "drivePath": "",
            "finishedAt": 0.0,
            "message": "รับไฟล์เข้าคิว Colab GPU แล้ว...",
            "error": None,
            "gpu": GPU_NAME,
            "encoder": VIDEO_ENCODER,
            "work_dir": work_dir,
            "output_path": None,
            "cancel_event": threading.Event(),
        }

    t = threading.Thread(
        target=run_render_job,
        args=(job_id, work_dir, media_path, audio_path, cfg, overlay_path, subtitle_path),
        daemon=True,
    )
    t.start()
    return {"jobId": job_id, "gpu": GPU_NAME, "encoder": VIDEO_ENCODER}


@app.get("/render/status/{job_id}")
def get_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "jobId": job["jobId"],
            "status": job["status"],
            "progress": job["progress"],
            "frame": job["frame"],
            "totalFrames": job["totalFrames"],
            "renderFps": job["renderFps"],
            "etaSec": job["etaSec"],
            "fileSize": job.get("fileSize", 0),
            "driveSaved": job.get("driveSaved", False),
            "drivePath": job.get("drivePath", ""),
            "message": job["message"],
            "error": job["error"],
            "gpu": job["gpu"],
            "encoder": job["encoder"],
        }


@app.post("/render/cancel/{job_id}")
def cancel_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return {"ok": False}
        job["cancel_event"].set()
        return {"ok": True}


def _cleanup_job(job_id: str, work_dir: str):
    shutil.rmtree(work_dir, ignore_errors=True)
    with JOBS_LOCK:
        JOBS.pop(job_id, None)


def _cleanup_expired_jobs(ttl_sec=900.0):
    now = time.time()
    expired = []
    with JOBS_LOCK:
        for jid, j in list(JOBS.items()):
            fin = j.get("finishedAt", 0.0)
            if fin > 0 and (now - fin) > ttl_sec:
                expired.append((jid, j["work_dir"]))
                JOBS.pop(jid, None)
    for _, wd in expired:
        shutil.rmtree(wd, ignore_errors=True)


@app.get("/render/chunk/{job_id}")
def get_chunk(
    job_id: str,
    offset: int = Query(0, ge=0),
    length: int = Query(8 * 1024 * 1024, ge=1, le=16 * 1024 * 1024),
):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job["status"] != "done" or not job["output_path"]:
            raise HTTPException(status_code=404, detail="Rendered file not ready")
        out_mp4 = job["output_path"]
        job["finishedAt"] = time.time()
    if not os.path.exists(out_mp4):
        raise HTTPException(status_code=404, detail="Rendered file missing")
    with open(out_mp4, "rb") as f:
        f.seek(offset)
        data = f.read(length)
    return Response(content=data, media_type="application/octet-stream")


@app.post("/render/ack/{job_id}")
def ack_job(job_id: str, background_tasks: BackgroundTasks):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return {"ok": True}
        work_dir = job["work_dir"]
    background_tasks.add_task(_cleanup_job, job_id, work_dir)
    background_tasks.add_task(_cleanup_expired_jobs)
    return {"ok": True}


@app.get("/render/result/{job_id}")
def get_result(job_id: str, background_tasks: BackgroundTasks):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job["status"] != "done" or not job["output_path"]:
            raise HTTPException(status_code=404, detail="Rendered file not ready")
        out_mp4 = job["output_path"]
    background_tasks.add_task(_cleanup_expired_jobs)
    return FileResponse(out_mp4, media_type="video/mp4", filename="miximage_colab_render.mp4")


# --- Unified Page 2 AI Subtitle Studio Routes (/api/health, /api/lyrics/clean, /api/jobs) ---
try:
    import base64 as _b64, zlib as _zlib, sys as _sys
    from pathlib import Path as _Path
    _SUB_WORKER_DIR = _Path("/tmp/miximage_subtitle_engine")
    _SUB_WORKER_DIR.mkdir(parents=True, exist_ok=True)
    _SUB_MAP = json.loads(_zlib.decompress(_b64.b64decode("${SUBTITLE_BACKEND_BUNDLE_B64}")).decode("utf-8"))
    for _rel, _src_txt in _SUB_MAP.items():
        _dst = _SUB_WORKER_DIR / _rel
        _dst.parent.mkdir(parents=True, exist_ok=True)
        _dst.write_text(_src_txt, encoding="utf-8")
    if str(_SUB_WORKER_DIR) not in _sys.path:
        _sys.path.insert(0, str(_SUB_WORKER_DIR))
    for _mod_key in [k for k in list(_sys.modules) if k == "src" or k.startswith("src.")]:
        _sys.modules.pop(_mod_key, None)
    from src.api_server import create_subtitle_api_router as _create_subtitle_api_router
    app.include_router(_create_subtitle_api_router())
    SUBTITLE_AI_READY = True
except Exception as _sub_exc:
    print("Warning: Subtitle AI routes failed to initialize:", _sub_exc)
`;
}

export function getColabCell1LauncherLines(): string[] {
  const serverCode = generateColabServerPython();
  return [
    '# 🚀 MixImage Studio (Unified Page 1 VDO + Page 2 AI Subtitles) — Colab GPU Server\n',
    '# 1) ไปที่เมนู Runtime -> Change runtime type -> เลือก T4 GPU หรือ L4 GPU\n',
    '# 2) กดปุ่ม Play (▶) ด้านซ้ายของเซลล์นี้เพียงเซลล์เดียว แล้วนำลิงก์ https://xxxx.trycloudflare.com ไปวางในเว็บได้เลย!\n',
    '\n',
    'import os, re, shutil, socket, subprocess, sys, time, threading, urllib.request\n',
    '\n',
    'try:\n',
    '    from google.colab import drive\n',
    '    drive.mount("/content/drive")\n',
    '    os.makedirs("/content/drive/MyDrive/MixImage_3D_Renders", exist_ok=True)\n',
    '    os.makedirs("/content/drive/MyDrive/MixImage_3D_Overlays", exist_ok=True)\n',
    '    print("💾 เชื่อม Google Drive สำเร็จ! พร้อมเซฟผลลัพธ์ตรงเข้า MyDrive/MixImage_3D_Renders")\n',
    'except Exception as e:\n',
    '    print("ℹ️ ไม่ได้เชื่อม Google Drive (ยังเรนเดอร์ VDO และซิงค์ซับ AI ส่งกลับหน้าเว็บได้ตามปกติ)")\n',
    '\n',
    'print("📦 [1/3] กำลังติดตั้งไลบรารีเรนเดอร์ VDO 3D & AI ซิงค์ซับ (Demucs + Faster-Whisper + CUDA 12 + PyThaiNLP)...")\n',
    'subprocess.run([\n',
    '    sys.executable, "-m", "pip", "install", "-q",\n',
    '    "fastapi", "uvicorn", "python-multipart", "opencv-python-headless",\n',
    '    "librosa", "scipy", "soundfile", "faster-whisper>=1.1.0",\n',
    '    "stable-ts>=2.17.4", "nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9.0.0",\n',
    '    "demucs>=4.0.1", "pythainlp>=5.0.4",\n',
    '    "python-dotenv>=1.0.1", "pandas>=2.0.0"\n',
    '], check=True)\n',
    '\n',
    '# Register CUDA 12 cuBLAS & cuDNN 9 libraries in system ldconfig so CTranslate2/Faster-Whisper loads on Colab CUDA 13\n',
    'import ctypes, site\n',
    'from pathlib import Path as _P\n',
    '_cu12_dirs = []\n',
    'for _sp in [*site.getsitepackages(), site.getusersitepackages()]:\n',
    '    _nv = _P(_sp) / "nvidia"\n',
    '    if _nv.is_dir():\n',
    '        for _lb in sorted(_nv.glob("*/lib")):\n',
    '            if _lb.is_dir() and str(_lb) not in _cu12_dirs:\n',
    '                _cu12_dirs.append(str(_lb))\n',
    'if _cu12_dirs:\n',
    '    _P("/etc/ld.so.conf.d/miximage-nvidia-cu12.conf").write_text("\\n".join(_cu12_dirs) + "\\n", encoding="utf-8")\n',
    '    subprocess.run(["ldconfig"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)\n',
    '    os.environ["LD_LIBRARY_PATH"] = ":".join([*_cu12_dirs, os.environ.get("LD_LIBRARY_PATH", "")]).strip(":")\n',
    '_CU12_PRELOADED = []\n',
    'for _lib_name in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"):\n',
    '    try:\n',
    '        _CU12_PRELOADED.append(ctypes.CDLL(_lib_name))\n',
    '    except OSError:\n',
    '        for _d in _cu12_dirs:\n',
    '            _cand = _P(_d) / _lib_name\n',
    '            if _cand.is_file():\n',
    '                try:\n',
    '                    _CU12_PRELOADED.append(ctypes.CDLL(str(_cand)))\n',
    '                    break\n',
    '                except OSError:\n',
    '                    pass\n',
    'print(f"⚡ CUDA 12 cuBLAS/cuDNN สำหรับ Faster-Whisper: {\'✅ พร้อมใช้งานบน GPU\' if len(_CU12_PRELOADED) >= 2 else \'🟡 Fallback Mode\'}")\n',
    '\n',
    'print("🔤 [2/3] กำลังเตรียมฟอนต์ภาษาไทย (Noto Sans Thai / Prompt / Kanit) และ Cloudflare Tunnel...")\n',
    'if shutil.which("apt-get"):\n',
    '    subprocess.run(["apt-get", "-qq", "update"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n',
    '    subprocess.run(["apt-get", "-qq", "install", "-y", "ffmpeg", "fonts-noto-core", "fonts-thai-tlwg", "openssh-client"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n',
    'os.makedirs("/usr/local/share/fonts/miximage", exist_ok=True)\n',
    'for _fname, _furl in [\n',
    '    ("NotoSansThai-Bold.ttf", "https://github.com/google/fonts/raw/main/ofl/notosansthai/NotoSansThai%5Bwdth%2Cwght%5D.ttf"),\n',
    '    ("Prompt-Bold.ttf", "https://github.com/google/fonts/raw/main/ofl/prompt/Prompt-Bold.ttf"),\n',
    '    ("Kanit-Bold.ttf", "https://github.com/google/fonts/raw/main/ofl/kanit/Kanit-Bold.ttf"),\n',
    ']:\n',
    '    _fpath = f"/usr/local/share/fonts/miximage/{_fname}"\n',
    '    if not os.path.exists(_fpath):\n',
    '        try:\n',
    '            urllib.request.urlretrieve(_furl, _fpath)\n',
    '        except Exception:\n',
    '            pass\n',
    'if shutil.which("fc-cache"):\n',
    '    subprocess.run(["fc-cache", "-f"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n',
    '\n',
    '_cf_bin = "/usr/local/bin/cloudflared"\n',
    'if not os.path.exists(_cf_bin) or os.path.getsize(_cf_bin) < 1000000:\n',
    '    try:\n',
    '        urllib.request.urlretrieve(\n',
    '            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",\n',
    '            _cf_bin,\n',
    '        )\n',
    '        os.chmod(_cf_bin, 0o755)\n',
    '    except Exception as _cf_dl_err:\n',
    '        print(f"⚠️ โหลด cloudflared ไม่สำเร็จ ({_cf_dl_err}) — จะสลับใช้ localhost.run HTTPS สำรอง", flush=True)\n',
    '\n',
    `server_code = ${JSON.stringify(serverCode)}\n`,
    'with open("colab_render_server.py", "w", encoding="utf-8") as f:\n',
    '    f.write(server_code)\n',
    '\n',
    'import importlib, uvicorn\n',
    'subprocess.run(["pkill", "-f", "cloudflared"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n',
    'subprocess.run(["pkill", "-f", "nokey@localhost.run"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n',
    'if "colab_render_server" in sys.modules:\n',
    '    srv = importlib.reload(sys.modules["colab_render_server"])\n',
    'else:\n',
    '    import colab_render_server as srv\n',
    '\n',
    'with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:\n',
    '    _s.bind(("127.0.0.1", 0))\n',
    '    SERVER_PORT = _s.getsockname()[1]\n',
    '\n',
    'print(f"🚀 [3/3] กำลังเปิดเซิร์ฟเวอร์ GPU (VDO 3D + ซับ AI) บนพอร์ต {SERVER_PORT}...")\n',
    'threading.Thread(\n',
    '    target=lambda: uvicorn.run(srv.app, host="127.0.0.1", port=SERVER_PORT, log_level="warning"),\n',
    '    daemon=True,\n',
    ').start()\n',
    '\n',
    '_ready = False\n',
    'for _ in range(40):\n',
    '    try:\n',
    '        with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=2) as r1:\n',
    '            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/api/health", timeout=2) as r2:\n',
    '                if r1.status == 200 and r2.status == 200:\n',
    '                    _ready = True\n',
    '                    break\n',
    '    except Exception:\n',
    '        time.sleep(0.5)\n',
    '\n',
    'if not _ready:\n',
    '    raise RuntimeError("เซิร์ฟเวอร์ภายในยังไม่ตอบสนอง กรุณากดรันเซลล์นี้อีกครั้ง")\n',
    '\n',
    'def _wait_cloudflare_dns(public_url, max_wait_sec=10.0):\n',
    '    host = public_url.replace("https://", "").replace("http://", "").split("/")[0]\n',
    '    deadline = time.time() + max_wait_sec\n',
    '    while time.time() < deadline:\n',
    '        try:\n',
    '            req = urllib.request.Request(\n',
    '                f"https://1.1.1.1/dns-query?name={host}&type=A",\n',
    '                headers={"Accept": "application/dns-json", "User-Agent": "MixImageColab/1.0"},\n',
    '            )\n',
    '            with urllib.request.urlopen(req, timeout=3) as resp:\n',
    '                if resp.status == 200:\n',
    '                    body = resp.read().decode("utf-8", errors="ignore")\n',
    '                    if \'"Answer"\' in body:\n',
    '                        return True\n',
    '        except Exception:\n',
    '            pass\n',
    '        time.sleep(1.0)\n',
    '    return False\n',
    '\n',
    'def _print_ready_banner(public_url, dns_ready, provider_label="Cloudflare Edge"):\n',
    '    print("\\n" + "=" * 70, flush=True)\n',
    '    print("🟢 MIXIMAGE STUDIO (หน้า 1 VDO + หน้า 2 ซับ AI) — พร้อมใช้งานแล้ว!", flush=True)\n',
    '    print(f"   GPU: {srv.GPU_NAME} | Encoder: {srv.VIDEO_ENCODER} | ซับ AI: {srv.SUBTITLE_AI_READY} | Drive: {srv._is_drive_mounted()}", flush=True)\n',
    '    if dns_ready:\n',
    '        print(f"   DNS: ✅ {provider_label} พร้อมรับการเชื่อมต่อจากหน้าเว็บทันที", flush=True)\n',
    '    else:\n',
    '        print("   DNS: ⏳ รอ ~5 วินาทีแล้วกดปุ่ม ทดสอบ ในหน้าเว็บได้เลย", flush=True)\n',
    '    print("👉 คัดลอกลิงก์ด้านล่างไปวางในช่อง Colab Server (ใช้ได้ทั้งหน้า 1 และหน้า 2):", flush=True)\n',
    '    print(f"\\n   {public_url}\\n", flush=True)\n',
    '    print("=" * 70 + "\\n", flush=True)\n',
    '    print(f"⚡ สถานะ: เชื่อมต่อ {provider_label} สำเร็จแล้ว (เปิดเซลล์นี้ค้างไว้ขณะใช้งาน — กด Stop เมื่อเลิกใช้)", flush=True)\n',
    '\n',
    'def _startup_watchdog(proc, state, logs_ref, lbl, timeout_sec=22.0):\n',
    '    deadline = time.time() + timeout_sec\n',
    '    while time.time() < deadline:\n',
    '        if state["announced"] or state["done"] or proc.poll() is not None:\n',
    '            return\n',
    '        time.sleep(0.5)\n',
    '    if not state["announced"] and not state["done"] and proc.poll() is None:\n',
    '        state["timed_out"] = True\n',
    '        print(f"⏱️ {lbl} เชื่อมต่อเกิน {int(timeout_sec)} วินาที — กำลังสลับช่องทางสำรองอัตโนมัติ...", flush=True)\n',
    '        if logs_ref:\n',
    '            print("   [log ล่าสุด]: " + " | ".join(logs_ref[-3:]), flush=True)\n',
    '        try:\n',
    '            proc.terminate()\n',
    '        except Exception:\n',
    '            pass\n',
    '        time.sleep(2.0)\n',
    '        if proc.poll() is None:\n',
    '            try:\n',
    '                proc.kill()\n',
    '            except Exception:\n',
    '                pass\n',
    '\n',
    '_has_cf = os.path.exists(_cf_bin) and os.path.getsize(_cf_bin) >= 1000000\n',
    '_has_ssh = bool(shutil.which("ssh"))\n',
    '_strategies = []\n',
    'if _has_cf:\n',
    '    _strategies.append((\n',
    '        "cf",\n',
    '        "Cloudflare Tunnel (auto/http2)",\n',
    '        [_cf_bin, "tunnel", "--protocol", "http2", "--url", f"http://127.0.0.1:{SERVER_PORT}", "--no-autoupdate"],\n',
    '        re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com"),\n',
    '        "Cloudflare Edge",\n',
    '    ))\n',
    '    _strategies.append((\n',
    '        "cf",\n',
    '        "Cloudflare Tunnel (IPv4/quic)",\n',
    '        [_cf_bin, "tunnel", "--edge-ip-version", "4", "--protocol", "quic", "--url", f"http://127.0.0.1:{SERVER_PORT}", "--no-autoupdate"],\n',
    '        re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com"),\n',
    '        "Cloudflare Edge",\n',
    '    ))\n',
    'if _has_ssh:\n',
    '    _strategies.append((\n',
    '        "lhr",\n',
    '        "localhost.run HTTPS (*.lhr.life)",\n',
    '        [\n',
    '            "ssh", "-T",\n',
    '            "-o", "StrictHostKeyChecking=no",\n',
    '            "-o", "UserKnownHostsFile=/dev/null",\n',
    '            "-o", "BatchMode=yes",\n',
    '            "-o", "ServerAliveInterval=30",\n',
    '            "-o", "ServerAliveCountMax=3",\n',
    '            "-o", "ConnectTimeout=15",\n',
    '            "-o", "ExitOnForwardFailure=yes",\n',
    '            "-R", f"80:127.0.0.1:{SERVER_PORT}",\n',
    '            "nokey@localhost.run",\n',
    '        ],\n',
    '        re.compile(r"https://[a-zA-Z0-9-]+\\.lhr\\.life"),\n',
    '        "localhost.run HTTPS",\n',
    '    ))\n',
    'if not _strategies:\n',
    '    raise RuntimeError("ไม่พบทั้ง cloudflared และ ssh ในเครื่อง Colab")\n',
    '\n',
    '# Keep tunnel alive forever until user clicks Stop; rotate across Cloudflare & localhost.run with 22s startup watchdog\n',
    'attempt = 0\n',
    'strat_idx = 0\n',
    'tunnel_proc = None\n',
    'try:\n',
    '    while True:\n',
    '        attempt += 1\n',
    '        kind, label, cmd, url_re, provider_label = _strategies[strat_idx % len(_strategies)]\n',
    '        strat_idx += 1\n',
    '        print(f"🌐 กำลังเปิด {label} (รอบที่ {attempt})...", flush=True)\n',
    '\n',
    '        tunnel_proc = subprocess.Popen(\n',
    '            cmd,\n',
    '            stdin=subprocess.DEVNULL,\n',
    '            stdout=subprocess.PIPE,\n',
    '            stderr=subprocess.STDOUT,\n',
    '            text=True,\n',
    '            bufsize=1,\n',
    '        )\n',
    '        tunnel_url = None\n',
    '        registered = False\n',
    '        tail_logs = []\n',
    '        err_printed = 0\n',
    '        state = {"announced": False, "timed_out": False, "rate_limited": False, "done": False}\n',
    '        threading.Thread(\n',
    '            target=_startup_watchdog,\n',
    '            args=(tunnel_proc, state, tail_logs, label, 22.0),\n',
    '            daemon=True,\n',
    '        ).start()\n',
    '\n',
    '        for raw_line in tunnel_proc.stdout:\n',
    '            clean_ln = raw_line.strip()\n',
    '            if clean_ln:\n',
    '                tail_logs.append(clean_ln)\n',
    '                if len(tail_logs) > 8:\n',
    '                    tail_logs.pop(0)\n',
    '            low = clean_ln.lower()\n',
    '            if kind == "cf" and not state["announced"]:\n',
    '                if "429" in low or "too many requests" in low:\n',
    '                    state["rate_limited"] = True\n',
    '                    print(f"⚠️ Cloudflare Quick Tunnel ถูกจำกัดสิทธิ์ชั่วคราว (429): {clean_ln[:140]}", flush=True)\n',
    '                    try:\n',
    '                        tunnel_proc.terminate()\n',
    '                    except Exception:\n',
    '                        pass\n',
    '                    break\n',
    '                if err_printed < 3 and (" err " in f" {low} " or "failed to request quick tunnel" in low or "error creating quick tunnel" in low):\n',
    '                    err_printed += 1\n',
    '                    print(f"   ⚠️ [log] {clean_ln[:160]}", flush=True)\n',
    '            if not tunnel_url:\n',
    '                m = url_re.search(raw_line)\n',
    '                if m:\n',
    '                    tunnel_url = m.group(0)\n',
    '                    if kind == "cf":\n',
    '                        print(f"⏳ ได้รับลิงก์ {tunnel_url} — กำลังรอเชื่อมต่อ Cloudflare Edge...", flush=True)\n',
    '                    else:\n',
    '                        registered = True\n',
    '            if kind == "cf" and ("registered tunnel connection" in low or ("connindex=" in low and "location=" in low)):\n',
    '                registered = True\n',
    '            if tunnel_url and registered and not state["announced"]:\n',
    '                state["announced"] = True\n',
    '                dns_ok = _wait_cloudflare_dns(tunnel_url, max_wait_sec=10.0) if kind == "cf" else True\n',
    '                _print_ready_banner(tunnel_url, dns_ok, provider_label)\n',
    '\n',
    '        state["done"] = True\n',
    '        rc = tunnel_proc.wait()\n',
    '        if getattr(srv, "SHUTDOWN_REQUESTED", False):\n',
    '            print("\\n🛑 ได้รับคำสั่งปิดเครื่องจากหน้าเว็บ — กำลังคืนทรัพยากร Colab GPU (runtime.unassign)...", flush=True)\n',
    '            try:\n',
    '                from google.colab import runtime\n',
    '                runtime.unassign()\n',
    '            except Exception:\n',
    '                pass\n',
    '            break\n',
    '        if state["rate_limited"] and _has_ssh:\n',
    '            for _idx, _item in enumerate(_strategies):\n',
    '                if _item[0] == "lhr":\n',
    '                    strat_idx = _idx\n',
    '                    break\n',
    '            print("🔀 สลับไปใช้ช่องทางสำรอง localhost.run HTTPS (*.lhr.life) ทันที...", flush=True)\n',
    '            time.sleep(1.5)\n',
    '            continue\n',
    '        if not state["timed_out"]:\n',
    '            print(f"⚠️ {label} หยุดทำงาน (exit={rc}) — กำลังเชื่อมต่อใหม่ใน 3 วินาที...", flush=True)\n',
    '            if tail_logs:\n',
    '                print("   [log ล่าสุด]: " + " | ".join(tail_logs[-3:]), flush=True)\n',
    '            time.sleep(3)\n',
    '        else:\n',
    '            time.sleep(1.5)\n',
    'except KeyboardInterrupt:\n',
    '    print("\\n🛑 หยุดการทำงานของ MixImage Studio Colab GPU Server เรียบร้อยแล้ว", flush=True)\n',
    '    try:\n',
    '        if tunnel_proc is not None:\n',
    '            tunnel_proc.terminate()\n',
    '    except Exception:\n',
    '        pass\n',
  ];
}

export function getColabCell1LauncherPython(): string {
  return getColabCell1LauncherLines().join('');
}

export function generateColabNotebookJson(): string {
  const overlayCode = generate3dOverlayPython();
  const cell1Lines = getColabCell1LauncherLines();

  const cell2OverlayLines = [
    '#@title (ตัวเลือกเสริม) เซลล์ที่ 2: เจนคลังคลื่นเสียง/แสง 3D Overlay Loop เก็บลง MyDrive/MixImage_3D_Overlays\n',
    'PACK = "waveform_6_styles" #@param ["waveform_6_styles", "ambient_6_styles", "single_style"]\n',
    'STYLE = "wave_silk_pulse" #@param ["wave_silk_pulse", "wave_3d_eq_bars", "wave_radial_spectrum", "wave_mirror_horizon", "wave_plasma_hills", "wave_twin_ribbon", "aurora_ribbon_3d", "liquid_chrome_torus", "neon_horizon_mesh", "orbital_particle_galaxy", "prism_glass_rings", "velvet_bokeh_storm"]\n',
    'PALETTE = "aurora_cyan" #@param ["aurora_cyan", "sunset_gold", "midnight_violet", "cyber_magenta", "emerald_ice"]\n',
    'RESOLUTION = "1920x1080 (16:9)" #@param ["1920x1080 (16:9)", "1080x1080 (1:1)", "1080x1920 (9:16)"]\n',
    'FPS = 60 #@param [30, 60] {type:"raw"}\n',
    'LOOP_SEC = 10 #@param {type:"slider", min:6, max:20, step:2}\n',
    'GLOW = 1.0 #@param {type:"slider", min:0.4, max:1.8, step:0.1}\n',
    'FORMAT = "mp4_screen" #@param ["mp4_screen", "webm_alpha"]\n',
    '\n',
    'import os\n',
    'out_dir = "/content/drive/MyDrive/MixImage_3D_Overlays" if os.path.isdir("/content/drive/MyDrive") else "/content/MixImage_3D_Overlays"\n',
    'os.makedirs(out_dir, exist_ok=True)\n',
    `overlay_code = ${JSON.stringify(overlayCode)}\n`,
    'with open("overlay_3d_engine.py", "w", encoding="utf-8") as f:\n',
    '    f.write(overlay_code)\n',
    'import overlay_3d_engine as ov3d\n',
    'w, h = ov3d.RESOLUTION_MAP[RESOLUTION]\n',
    'ext = "webm" if FORMAT == "webm_alpha" else "mp4"\n',
    'if PACK == "waveform_6_styles":\n',
    '    targets, prefix = ov3d.WAVE_STYLE_KEYS, "wave3d"\n',
    'elif PACK == "ambient_6_styles":\n',
    '    targets, prefix = ov3d.STYLE_KEYS, "shader3d"\n',
    'else:\n',
    '    targets, prefix = [STYLE], ("wave3d" if STYLE in ov3d.WAVE_STYLE_KEYS else "shader3d")\n',
    'for st in targets:\n',
    '    out_path = os.path.join(out_dir, f"{prefix}_{st}_{PALETTE}_{w}x{h}_{FPS}fps_{LOOP_SEC}s.{ext}")\n',
    '    ov3d.render_overlay_clip(style=st, palette_name=PALETTE, out_path=out_path, width=w, height=h, fps=int(FPS), loop_sec=int(LOOP_SEC), glow=float(GLOW), output_format=FORMAT)\n',
    'print("🎉 เจนคลังคลื่นเสียง 3D Overlay Loop เสร็จเรียบร้อย! เปิดแท็บ Google Drive ใน MixImage Studio แล้วค้นหา \\"wave3d_\\" กด \\"✦ ใช้เป็น 3D Overlay\\" ได้เลย")\n',
  ];

  const notebook = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      colab: {
        name: 'MixImage_Studio_Colab_GPU.ipynb',
        provenance: [],
        gpuType: 'L4',
      },
      kernelspec: {
        name: 'python3',
        display_name: 'Python 3',
      },
      accelerator: 'GPU',
    },
    cells: [
      {
        cell_type: 'markdown',
        metadata: {},
        source: [
          '# MixImage Studio — Unified Colab 3D GPU Suite (โหมด 1 + 2 ในโน้ตบุ๊กเดียว)\n',
          '\n',
          '1. เลือกเมนู **Runtime → Change runtime type → L4 GPU** *(แนะนำสุด: มีชิป `h264_nvenc` เร็วมากและใช้โควตาน้อยกว่า A100)*\n',
          '2. **โหมด 1 (เรนเดอร์ MV คลื่น 3D ซิงก์เพลงใหม่ 100%):** กด **▶ Run** เซลล์ที่ 1 เพื่อเชื่อม Google Drive + เปิดเซิร์ฟเวอร์ แล้ววางลิงก์ `https://....trycloudflare.com` ในหน้า **ส่งออกวิดีโอ .MP4** ของ [MixImage Studio](https://mixsub.miximage.shop/) — เลือก **เซฟตรงลง `MyDrive/MixImage_3D_Renders/`** ได้เลยไม่ต้องโหลดไฟล์ใหญ่ผ่าน Tunnel!\n',
          '3. **โหมด 2 (เจนคลัง 3D Overlay Loop เก็บใน Drive ใช้ซ้ำทุกเพลง):** กด **▶ Run** เซลล์ที่ 2 ด้านล่างได้ทันทีเพื่อสร้างลูป 60fps ไร้รอยต่อเก็บไว้ที่ `MyDrive/MixImage_3D_Overlays/`\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: cell1Lines,
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: cell2OverlayLines,
      },
    ],
  };

  return JSON.stringify(notebook, null, 2);
}
