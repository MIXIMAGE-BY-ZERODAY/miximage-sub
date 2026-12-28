import type { CleanedLyricsInfo, LyricsCleanOptions } from './types';

export const SAMPLE_SUNO_SHEET = `*ชื่อเพลง : คืนที่ดาวไม่หลับ (Sleepless Starlight)
*สไตร์ : Thai Pop Ballad, Acoustic Guitar, Emotional Vocal, Slow 74 BPM
*เนกทีป : EDM, Heavy Metal, Screaming, Autotune
*เนื้อเพลง :

[Intro]
(กีตาร์โปร่งบรรเลงเบาๆ 4 ห้อง)

[Verse 1]
มองดูดาวบนฟ้า~~~ ในคืนที่เงียบเหงา (ร้องนุ่มลึก)
ลมหนาวพัดมาเบา~เบา ใจยังคิดถึงเธอ

[Pre-Chorus]
(เสียงประสานแผ่วเบา)
ต่อให้เวลาจะผ่านไปนานแค่ไหน~

[Chorus]
ยังรักเธอเหมือนเดิม~~~ ไม่เคยเปลี่ยนไป (ขึ้นเสียงสูง มีพลัง)
Still loving you tonight~ under the starlight [Strings swell]

[Guitar Solo]
(โซโล่กีตาร์ไฟฟ้า 8 ห้อง)

[Outro]
หลับตาลงนะคนดี~~~ (กระซิบเบาๆ)
[Fade out]
[End]`;

const TITLE_RE =
  /^\s*(?:[*#\->\u2022]+\s*)?(?:ชื่อเพลง|song\s*title|title)\s*[:：\-—]+\s*(.+?)\s*$/i;
const STARRED_LYRICS_HEADER_RE =
  /^\s*[*#]+\s*\*{0,2}\s*(?:เนื้อเพลง|เนื้อร้อง|lyrics?)\s*\*{0,2}\s*(?:[:：\-—]+\s*(.*))?$/i;
const PLAIN_LYRICS_HEADER_RE =
  /^\s*(?:เนื้อเพลง|เนื้อร้อง|lyrics?)\s*(?:[:：]+\s*(.*))?$/i;
const FOOTER_HEADER_RE =
  /^\s*\*+\s*(?:ปกเพลง|ภาพปก|เครดิต|หมายเหตุ|คำแนะนำ|cover\s*prompt|image\s*prompt|notes?)(?=\s|[:：\-—([*]|$).*$/i;
const STARRED_METADATA_RE =
  /^\s*\*+\s*(?:ชื่อเพลง|สไตร์|สไตล์|แนวเพลง|เนกทีป|เนกาทีฟ|ไม่เอา|ความยาว|จังหวะ|คีย์|โทน|อารมณ์|เสียงร้อง|นักร้อง|ศิลปิน|ผู้แต่ง|ดนตรี|โปรดิวเซอร์|หมายเหตุ|ปกเพลง|ภาพปก|เครดิต|title|song\s*title|style(?:\s+of\s+music)?|music\s+style|genre|negative(?:\s+prompt)?|exclude(?:\s+styles?)?|bpm|tempo|key|mood|vocals?|prompt)(?=\s|[:：\-—([*]|$).*$/i;
const KEYVAL_METADATA_RE =
  /^\s*(?:ชื่อเพลง|สไตร์|สไตล์|แนวเพลง|เนกทีป|เนกาทีฟ|ไม่เอา|song\s*title|style\s+of\s+music|music\s+style|negative\s+prompt|exclude\s+styles?)\s*[:：\-—].*$/i;
const HR_RE = /^\s*[-=_*~]{3,}\s*$/;
const ZERO_WIDTH_RE = /[\u200b\u200c\u200d\ufeff]/g;
const SQUARE_BRACKET_RE = /\[[^[\]]{0,400}\]|［[^［］]{0,400}］/g;
const PAREN_RE = /\([^()]{0,400}\)|（[^（）]{0,400}）/g;
const UNCLOSED_SECTION_RE =
  /^\s*[[(（［]\s*(?:intro|outro|verse|chorus|pre[\s-]?chorus|post[\s-]?chorus|hook|bridge|solo|instrumental|interlude|break|drop|end|ending|fade\s*out|guitar\s*solo|piano\s*solo|อินโทร|เอาท์โทร|ท่อนฮุก|ท่อนแยก|ดนตรี|โซโล่|จบเพลง)(?=\s|[:：\-—\])）］0-9]|$)[^\n]*$/i;
const SUSTAIN_RE = /[~～〰∼♪♫♬♩]+/g;
const SPOKEN_CHAR_RE = /[A-Za-z0-9\u0E00-\u0E7F]/;

function stripNested(text: string, regex: RegExp): { output: string; count: number } {
  let current = text;
  let total = 0;
  for (let pass = 0; pass < 8; pass += 1) {
    let passCount = 0;
    current = current.replace(regex, () => {
      passCount += 1;
      return ' ';
    });
    if (passCount === 0) break;
    total += passCount;
  }
  return { output: current, count: total };
}

export function cleanLyricsClient(
  rawText: string,
  options: LyricsCleanOptions = {
    sliceFromLyricsHeader: true,
    stripBrackets: true,
    stripParentheses: true,
    stripSustainMarks: true,
  }
): CleanedLyricsInfo {
  if (!rawText || !rawText.trim()) {
    return {
      cleanedText: '',
      lines: [],
      detectedTitle: null,
      slicedHeader: false,
      removedTagsCount: 0,
    };
  }

  const normalized = rawText.replace(/\r\n?/g, '\n').replace(ZERO_WIDTH_RE, '');
  const rawLines = normalized.split('\n');

  let detectedTitle: string | null = null;
  for (const ln of rawLines.slice(0, 20)) {
    const m = TITLE_RE.exec(ln);
    if (m && m[1]?.trim()) {
      detectedTitle = m[1].trim();
      break;
    }
  }

  let slicedHeader = false;
  let workingLines = [...rawLines];

  if (options.sliceFromLyricsHeader) {
    for (let i = 0; i < workingLines.length; i += 1) {
      const mStar = STARRED_LYRICS_HEADER_RE.exec(workingLines[i]);
      const mPlain = mStar ? null : PLAIN_LYRICS_HEADER_RE.exec(workingLines[i]);
      const matched = mStar || mPlain;
      if (matched) {
        slicedHeader = true;
        const trailing = (matched[1] || '').trim();
        const after = workingLines.slice(i + 1);
        workingLines = trailing ? [trailing, ...after] : after;
        break;
      }
    }
  }

  const filteredLines: string[] = [];
  for (const ln of workingLines) {
    if (options.sliceFromLyricsHeader && FOOTER_HEADER_RE.test(ln)) {
      break;
    }
    if (HR_RE.test(ln)) continue;
    if (
      options.sliceFromLyricsHeader &&
      (STARRED_METADATA_RE.test(ln) || KEYVAL_METADATA_RE.test(ln))
    ) {
      continue;
    }
    filteredLines.push(ln);
  }

  let body = filteredLines.join('\n');
  let removedTagsCount = 0;

  if (options.stripBrackets) {
    const res = stripNested(body, SQUARE_BRACKET_RE);
    body = res.output;
    removedTagsCount += res.count;
  }

  if (options.stripParentheses) {
    const res = stripNested(body, PAREN_RE);
    body = res.output;
    removedTagsCount += res.count;
  }

  const stanzaLines: string[] = [];
  const sungLines: string[] = [];

  for (const rawLn of body.split('\n')) {
    let line = rawLn.trim();
    if (!line) {
      stanzaLines.push('');
      continue;
    }
    if ((options.stripBrackets || options.stripParentheses) && UNCLOSED_SECTION_RE.test(line)) {
      removedTagsCount += 1;
      continue;
    }
    line = line.replace(/^\s*[*\u2022]+\s+/, '');
    if (options.stripSustainMarks) {
      line = line.replace(/([A-Za-z])[~～〰∼]+([A-Za-z])/g, '$1 $2');
      line = line.replace(SUSTAIN_RE, '');
    }
    line = line.replace(/[ \t]{2,}/g, ' ').trim();
    if (!line || !SPOKEN_CHAR_RE.test(line)) continue;

    stanzaLines.push(line);
    sungLines.push(line);
  }

  const collapsed: string[] = [];
  let prevBlank = true;
  for (const ln of stanzaLines) {
    if (ln === '') {
      if (!prevBlank) collapsed.push('');
      prevBlank = true;
    } else {
      collapsed.push(ln);
      prevBlank = false;
    }
  }
  while (collapsed.length > 0 && collapsed[collapsed.length - 1] === '') {
    collapsed.pop();
  }

  return {
    cleanedText: collapsed.join('\n'),
    lines: sungLines,
    detectedTitle,
    slicedHeader,
    removedTagsCount,
  };
}

export async function decodeUploadedTextFile(file: File): Promise<string> {
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);

  if (
    bytes.length >= 2 &&
    ((bytes[0] === 0xff && bytes[1] === 0xfe) || (bytes[0] === 0xfe && bytes[1] === 0xff))
  ) {
    return new TextDecoder('utf-16').decode(bytes);
  }

  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return new TextDecoder('windows-874').decode(bytes);
  }
}
