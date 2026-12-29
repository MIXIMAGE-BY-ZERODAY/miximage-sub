import test from 'node:test';
import assert from 'node:assert/strict';
import { cleanLyricsClient, SAMPLE_SUNO_SHEET } from './lyricsCleaner';
import {
  buildAudioPayloadForSubtitleSync,
  encodeMultiChannelPcm16Wav,
  normalizeEndpointUrl,
} from './apiClient';
import {
  resolveActiveSubtitleMediaInfo,
  sanitizeMediaStem,
  serializeStudioCuesToSrt,
  serializeStudioCuesToVtt,
} from './subtitleSerializer';
import {
  generateColabServerPython,
  getColabCell1LauncherPython,
  normalizeColabUrl,
} from '../engine/colabBridge';

test('normalizeEndpointUrl and normalizeColabUrl extract trycloudflare URLs from noisy console pastes', () => {
  const noisy = '  👉 คัดลอกลิงก์: https://nhs-audit-films-improving.trycloudflare.com/  \n';
  assert.equal(
    normalizeEndpointUrl(noisy),
    'https://nhs-audit-films-improving.trycloudflare.com'
  );
  assert.equal(
    normalizeColabUrl(noisy),
    'https://nhs-audit-films-improving.trycloudflare.com'
  );
  const noisyLhr = '   https://abc123def456.lhr.life/  \n';
  assert.equal(normalizeEndpointUrl(noisyLhr), 'https://abc123def456.lhr.life');
  assert.equal(normalizeColabUrl(noisyLhr), 'https://abc123def456.lhr.life');
  assert.equal(normalizeEndpointUrl('127.0.0.1:8000/'), 'http://127.0.0.1:8000');
});

test('cleanLyricsClient strips full Suno production sheet headers, brackets, parens, and sustain marks', () => {
  const res = cleanLyricsClient(SAMPLE_SUNO_SHEET);
  assert.equal(res.slicedHeader, true);
  assert.equal(res.detectedTitle, 'คืนที่ดาวไม่หลับ (Sleepless Starlight)');
  assert.ok(res.lines.length >= 5);
  assert.ok(!res.cleanedText.includes('*สไตร์'));
  assert.ok(!res.cleanedText.includes('['));
  assert.ok(!res.cleanedText.includes('('));
  assert.ok(!res.cleanedText.includes('~'));
});

test('sanitizeMediaStem strips video audio suffix and BPM tags cleanly', () => {
  assert.equal(
    sanitizeMediaStem('สับขาหลอก_MV.mp4 (เสียงจากวิดีโอ)'),
    'สับขาหลอก_MV'
  );
});

test('encodeMultiChannelPcm16Wav and buildAudioPayloadForSubtitleSync preserve stereo and report exact trimOffsetSec', () => {
  const sr = 16000;
  const mono = new Float32Array(sr * 4);
  for (let i = 0; i < mono.length; i += 1) mono[i] = Math.sin(i * 0.05) * 0.5;

  const wavBytes = encodeMultiChannelPcm16Wav([mono, mono], sr);
  assert.equal(String.fromCharCode(wavBytes[0], wavBytes[1], wavBytes[2], wavBytes[3]), 'RIFF');
  // numChannels at offset 22 should be 2 (stereo)
  const view = new DataView(wavBytes.buffer);
  assert.equal(view.getUint16(22, true), 2);

  // Untrimmed original file fast-path
  const origFile = new File([new Uint8Array(128)], 'song.mp3', { type: 'audio/mpeg' });
  const untrimmed = buildAudioPayloadForSubtitleSync({
    directMediaFile: null,
    sourceAudioFile: origFile,
    isUntrimmedFullSong: true,
    audioSamples: mono,
    audioBuffer: null,
    audioSampleRate: sr,
    startTimeSec: 0,
    durationSec: 4,
    sourceName: 'song.mp3',
  });
  assert.equal(untrimmed.file, origFile);
  assert.equal(untrimmed.trimOffsetSec, 0);

  // Trimmed slice path (startTimeSec = 1.5s, duration = 2.0s)
  const trimmed = buildAudioPayloadForSubtitleSync({
    directMediaFile: null,
    sourceAudioFile: origFile,
    isUntrimmedFullSong: false,
    audioSamples: mono,
    audioBuffer: null,
    audioSampleRate: sr,
    startTimeSec: 1.5,
    durationSec: 2.0,
    sourceName: 'song.mp3',
  });
  assert.equal(trimmed.trimOffsetSec, 1.5);
  assert.equal(trimmed.file.name, 'song.wav');
});

test('serializeStudioCuesToSrt and VTT shift timestamps accurately when Trim Start > 0', () => {
  const cues = [
    { startSec: 10.0, endSec: 12.5, text: 'ก่อนจุดตัด (ถูกข้าม)' },
    { startSec: 31.25, endSec: 34.0, text: 'ท่อนฮุกหลังตัด 30 วิ' },
  ];
  const srt = serializeStudioCuesToSrt(cues, 30.0);
  const vtt = serializeStudioCuesToVtt(cues, 30.0);

  assert.ok(!srt.includes('ก่อนจุดตัด'));
  assert.ok(srt.includes('1\n00:00:01,250 --> 00:00:04,000\nท่อนฮุกหลังตัด 30 วิ'));
  assert.ok(vtt.includes('00:00:01.250 --> 00:00:04.000'));
});

test('getColabCell1LauncherPython contains pure Python with dual /health and /api/health readiness checks and CUDA 12 libs', () => {
  const py = getColabCell1LauncherPython();
  assert.ok(!py.includes('\n!pip '), 'Cell 1 launcher must not rely on IPython !pip shell magic');
  assert.ok(py.includes('/health'));
  assert.ok(py.includes('/api/health'));
  assert.ok(py.includes('trycloudflare.com'));
  assert.ok(py.includes('nokey@localhost.run'));
  assert.ok(py.includes('_startup_watchdog'));
  assert.ok(py.includes('lhr\\.life'));
  assert.ok(py.includes('nvidia-cublas-cu12'));
  assert.ok(py.includes('nvidia-cudnn-cu12'));
  assert.ok(py.includes('ldconfig'));

  const serverPy = generateColabServerPython();
  assert.ok(serverPy.includes('fontsdir=/usr/local/share/fonts/miximage'));
});

test('resolveActiveSubtitleMediaInfo prioritizes separate song audio over muted background loop video', () => {
  // Exact user MV workflow: muted visual loop video + separate Thai song audio
  const mutedLoopWithSong = resolveActiveSubtitleMediaInfo({
    directMediaName: null,
    handedOffVideoName: null,
    videoName: 'reverseloop_1798113485321.mp4',
    videoAudioMode: 'mute',
    audioName: 'ทำไมยัง Unlove.wav',
    isDemoAudio: false,
  });
  assert.equal(mutedLoopWithSong.stem, 'ทำไมยัง Unlove');
  assert.equal(mutedLoopWithSong.sourceName, 'ทำไมยัง Unlove.wav');
  assert.ok(mutedLoopWithSong.badgeText.includes('ทำไมยัง Unlove.wav'));
  assert.ok(mutedLoopWithSong.badgeText.includes('reverseloop_1798113485321.mp4'));

  // Extracted video audio mode prioritizes videoName
  const extractedVideoAudio = resolveActiveSubtitleMediaInfo({
    directMediaName: null,
    handedOffVideoName: null,
    videoName: 'MV_ต้นฉบับ.mp4',
    videoAudioMode: 'extract',
    audioName: 'MV_ต้นฉบับ.mp4 (เสียงจากวิดีโอ)',
    isDemoAudio: false,
  });
  assert.equal(extractedVideoAudio.stem, 'MV_ต้นฉบับ');

  // Direct upload on Page 2 overrides Page 1 media
  const directOverride = resolveActiveSubtitleMediaInfo({
    directMediaName: 'เพลงใหม่หน้า2.mp3',
    handedOffVideoName: 'rendered.mp4',
    videoName: 'reverseloop.mp4',
    videoAudioMode: 'extract',
    audioName: 'old.wav',
    isDemoAudio: false,
  });
  assert.equal(directOverride.stem, 'เพลงใหม่หน้า2');
});

test('buildAudioPayloadForSubtitleSync handles null audioSamples gracefully when raw file is present', () => {
  const flacFile = new File([new Uint8Array(256)], 'เพลงมาสเตอร์.flac', { type: 'audio/flac' });
  const payload = buildAudioPayloadForSubtitleSync({
    directMediaFile: flacFile,
    sourceAudioFile: null,
    isUntrimmedFullSong: false,
    audioSamples: null,
    audioBuffer: null,
    audioSampleRate: 44100,
    startTimeSec: 0,
    durationSec: 180,
    sourceName: 'เพลงมาสเตอร์.flac',
  });
  assert.equal(payload.file, flacFile);
  assert.equal(payload.trimOffsetSec, 0);
});
