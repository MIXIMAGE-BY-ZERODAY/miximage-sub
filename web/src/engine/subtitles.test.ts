import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SUPPORTED_SUBTITLE_EXTENSIONS,
  SUBTITLE_PRESETS,
  buildAssSubtitleScript,
  clampSubtitleConfig,
  decodeSubtitleBuffer,
  getDefaultSubtitleConfig,
  parseSubtitleContent,
  sampleActiveSubtitles,
} from './subtitles';
import { getDefaultWaveformLayout } from './presets';
import { renderStudioFrame, RenderSurface } from './renderer';

test('parseSubtitleContent parses SRT, SBV, VTT, LRC, ASS, and timestamped TXT accurately', () => {
  const srt = `1
00:00:01,500 --> 00:00:04,200
สวัสดีโลกดนตรี
บรรทัดที่สอง

2
00:00:05,000 --> 00:00:08,500
<i>Feel the rhythm</i>`;
  const srtCues = parseSubtitleContent(srt, 'thai.srt');
  assert.equal(srtCues.length, 2);
  assert.equal(srtCues[0].startSec, 1.5);
  assert.equal(srtCues[0].endSec, 4.2);
  assert.equal(srtCues[0].text, 'สวัสดีโลกดนตรี\nบรรทัดที่สอง');
  assert.equal(srtCues[1].text, 'Feel the rhythm');

  const sbv = `0:00:02.000,0:00:05.500
YouTube line one[br]YouTube line two

0:00:06.100,0:00:09.000
Second cue`;
  const sbvCues = parseSubtitleContent(sbv, 'captions.sbv');
  assert.equal(sbvCues.length, 2);
  assert.equal(sbvCues[0].startSec, 2.0);
  assert.equal(sbvCues[0].endSec, 5.5);
  assert.equal(sbvCues[0].text, 'YouTube line one\nYouTube line two');

  const vtt = `WEBVTT

00:01.000 --> 00:03.500 align:center
<c>WebVTT Lyric</c>`;
  const vttCues = parseSubtitleContent(vtt, 'song.vtt');
  assert.equal(vttCues.length, 1);
  assert.equal(vttCues[0].startSec, 1.0);
  assert.equal(vttCues[0].endSec, 3.5);
  assert.equal(vttCues[0].text, 'WebVTT Lyric');

  const lrc = `[ti:Test Song]
[00:10.00][00:30.00]Chorus line
[00:14.50]Verse line`;
  const lrcCues = parseSubtitleContent(lrc, 'lyrics.lrc');
  assert.equal(lrcCues.length, 3);
  assert.equal(lrcCues[0].startSec, 10.0);
  assert.equal(lrcCues[0].endSec, 14.5);
  assert.equal(lrcCues[0].text, 'Chorus line');
  assert.equal(lrcCues[2].startSec, 30.0);

  const ass = `[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:03.00,0:00:07.50,Default,,0,0,0,,{\\fad(150,150)}Line A\\NLine B`;
  const assCues = parseSubtitleContent(ass, 'styled.ass');
  assert.equal(assCues.length, 1);
  assert.equal(assCues[0].startSec, 3.0);
  assert.equal(assCues[0].endSec, 7.5);
  assert.equal(assCues[0].text, 'Line A\nLine B');

  const txt = `0:02 First line
0:06 Second line`;
  const txtCues = parseSubtitleContent(txt, 'notes.txt');
  assert.equal(txtCues.length, 2);
  assert.equal(txtCues[0].startSec, 2);
  assert.equal(txtCues[0].endSec, 6);
});

test('decodeSubtitleBuffer handles UTF-8 BOM and legacy Thai windows-874 bytes', () => {
  const utf8Bom = new Uint8Array([0xef, 0xbb, 0xbf, ...new TextEncoder().encode('เพลงไทย')]);
  assert.equal(decodeSubtitleBuffer(utf8Bom.buffer), 'เพลงไทย');

  // "ไทย" in TIS-620 / Windows-874: 0xE4 0xB7 0xC2
  const tisThai = new Uint8Array([0xe4, 0xb7, 0xc2]);
  assert.equal(decodeSubtitleBuffer(tisThai.buffer), 'ไทย');
});

test('sampleActiveSubtitles handles Thai single mode and international dual mode with offset & fade', () => {
  const enCues = [{ startSec: 1.0, endSec: 5.0, text: 'Hold my hand tonight' }];
  const thCues = [{ startSec: 1.2, endSec: 5.2, text: 'จับมือฉันไว้คืนนี้' }];

  const cfgThai = clampSubtitleConfig({
    ...getDefaultSubtitleConfig(),
    enabled: true,
    mode: 'thai_single',
  });
  const s1 = sampleActiveSubtitles(thCues, enCues, 2.5, cfgThai);
  assert.equal(s1.primaryText, 'จับมือฉันไว้คืนนี้');
  assert.equal(s1.secondaryText, null);
  assert.equal(s1.primaryAlpha, 1);

  const cfgDual = clampSubtitleConfig({
    ...getDefaultSubtitleConfig(),
    enabled: true,
    mode: 'intl_dual',
    timeOffsetSec: 0.5,
    fadeMs: 200,
  });
  // At songTimeSec = 3.0 with +0.5s offset => samples at 2.5s
  const s2 = sampleActiveSubtitles(enCues, thCues, 3.0, cfgDual);
  assert.equal(s2.primaryText, 'Hold my hand tonight');
  assert.equal(s2.secondaryText, 'จับมือฉันไว้คืนนี้');
  assert.equal(s2.primaryAlpha, 1);
  assert.equal(s2.secondaryAlpha, 1);

  // Fade-in near cue start (1.0 + 0.5 = 1.5s -> at 1.6s alpha ~ 0.5)
  const sFade = sampleActiveSubtitles(enCues, thCues, 1.6, cfgDual);
  assert.ok(sFade.primaryAlpha > 0.3 && sFade.primaryAlpha < 0.7);
});

test('buildAssSubtitleScript stacks English above smaller Thai translation and aligns Trim Start', () => {
  assert.ok(SUPPORTED_SUBTITLE_EXTENSIONS.includes('.srt'));
  assert.ok(SUPPORTED_SUBTITLE_EXTENSIONS.includes('.sbv'));
  assert.equal(SUBTITLE_PRESETS.length, 4);

  const cfg = clampSubtitleConfig({
    ...getDefaultSubtitleConfig(),
    enabled: true,
    mode: 'intl_dual',
    fontFamily: 'Prompt',
    fontSize: 50,
    secondaryScale: 0.7,
    posY: 0.86,
  });

  const ass = buildAssSubtitleScript({
    primaryCues: [{ startSec: 12.0, endSec: 16.0, text: 'Dancing in the moonlight' }],
    secondaryCues: [{ startSec: 12.0, endSec: 16.0, text: 'เต้นรำใต้แสงจันทร์' }],
    config: cfg,
    width: 1920,
    height: 1080,
    startTimeSec: 10.0,
    durationSec: 20.0,
  });

  assert.ok(ass !== null);
  assert.ok(ass.includes('Style: Primary,Prompt,50,'));
  assert.ok(ass.includes('Style: Secondary,Prompt,35,'));
  // Trimmed by -10s => 0:00:02.00 to 0:00:06.00
  assert.ok(ass.includes('0:00:02.00,0:00:06.00,Secondary,'));
  assert.ok(ass.includes('0:00:02.00,0:00:06.00,Primary,'));
  assert.ok(ass.includes('Dancing in the moonlight'));
  assert.ok(ass.includes('เต้นรำใต้แสงจันทร์'));
});

test('renderStudioFrame draws dual EN+TH subtitles on top even when waveform is disabled', () => {
  const drawnTexts: string[] = [];
  const makeMock = () => {
    const ctx = {
      clearRect: () => {},
      fillRect: () => {},
      drawImage: () => {},
      beginPath: () => {},
      closePath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      quadraticCurveTo: () => {},
      bezierCurveTo: () => {},
      arc: () => {},
      fill: () => {},
      stroke: () => {},
      save: () => {},
      restore: () => {},
      translate: () => {},
      scale: () => {},
      createLinearGradient: () => ({ addColorStop: () => {} }),
      createRadialGradient: () => ({ addColorStop: () => {} }),
      measureText: (t: string) => ({ width: t.length * 16 }),
      fillText: (t: string) => {
        drawnTexts.push(t);
      },
      strokeText: () => {},
      fillStyle: '',
      strokeStyle: '',
      font: '',
      textAlign: 'center',
      textBaseline: 'middle',
      lineWidth: 1,
      lineCap: 'round',
      lineJoin: 'round',
      globalAlpha: 1,
      globalCompositeOperation: 'source-over',
      shadowBlur: 0,
      shadowColor: '',
      shadowOffsetX: 0,
      shadowOffsetY: 0,
      imageSmoothingEnabled: true,
      imageSmoothingQuality: 'high',
    } as unknown as CanvasRenderingContext2D;
    return {
      canvas: { width: 1280, height: 720, getContext: () => ctx } as unknown as HTMLCanvasElement,
      ctx,
    };
  };

  const base = makeMock();
  const ov = makeMock();
  const glow = makeMock();
  const work = makeMock();
  const target = makeMock();
  const surface: RenderSurface = {
    baseCanvas: base.canvas,
    overlayCanvas: ov.canvas,
    glowCanvas: glow.canvas,
    workCanvas: work.canvas,
    baseCtx: base.ctx,
    overlayCtx: ov.ctx,
    glowCtx: glow.ctx,
    workCtx: work.ctx,
    width: 1280,
    height: 720,
  };

  const cfg = clampSubtitleConfig({
    ...getDefaultSubtitleConfig(),
    enabled: true,
    mode: 'intl_dual',
    preset: 'glass_pill',
    boxOpacity: 0.58,
  });

  renderStudioFrame(
    target.ctx,
    surface,
    new Float32Array(64).fill(0.4),
    0.3,
    'silk_ribbon_flow',
    'cyberpunk',
    0.5,
    10,
    getDefaultWaveformLayout('silk_ribbon_flow'),
    0.1,
    undefined,
    false, // waveform OFF — subtitles must still render!
    0.5,
    2.5,
    undefined,
    undefined,
    {
      sample: {
        primaryText: 'Hold my hand tonight',
        primaryAlpha: 1,
        secondaryText: 'จับมือฉันไว้คืนนี้',
        secondaryAlpha: 1,
      },
      config: cfg,
    }
  );

  assert.ok(drawnTexts.includes('Hold my hand tonight'));
  assert.ok(drawnTexts.includes('จับมือฉันไว้คืนนี้'));
});
