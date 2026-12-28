"""Thai & bilingual Thai-English MV subtitle formatter using PyThaiNLP (`newmm`).

Handles:
- Word-boundary-safe tokenization (never splits a Thai or English word mid-word)
- Preset formatting:
  * Standard Pop/Ballad (`pop_ballad`, default): 1 line/cue, ~15–38 chars, ~2.0–4.5s
  * Rap / Fast Bars (`rap_fast`): up to 2 balanced lines/cue, ~38–44 chars/line
- Instrumental hallucination filtering (Auto Transcribe mode)
- Precision cue timing polish: ~50–100ms breathing gaps, zero overlaps, silent instrumental breaks
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

from pythainlp.tokenize import word_tokenize

from src.models import (
    ProcessingOptions,
    RawSegment,
    SubtitleCue,
    WordTiming,
    get_preset_spec,
)

# Thai combining vowels/tone marks & dependent characters that must never detach from preceding word
_THAI_DEPENDENT_START_RE = re.compile(r"^[\u0E30-\u0E3A\u0E45-\u0E4Eๆฯ]+$")
_TRAILING_PUNCT_RE = re.compile(r"^[,.;:!?\"'”’)\]}…]+$")
_OPENING_PUNCT_RE = re.compile(r"^[\"“‘(\[{]+$")
_ASCII_ALPHA_RE = re.compile(r"^[A-Za-z]+$")
_CONTRACTION_HEAD_RE = re.compile(r".*[A-Za-z]['’]$")
_CONTRACTION_TAIL_RE = re.compile(r"^['’][A-Za-z]+.*$")
_THAI_COMBINING_MARK_RE = re.compile(r"[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")
_SPOKEN_CONTENT_RE = re.compile(r"[A-Za-z0-9\u0E00-\u0E7F]")

# Common Whisper hallucinations during instrumental intros, solos, and outros
_HALLUCINATION_PHRASES: tuple[str, ...] = (
    "ขอบคุณที่รับชม",
    "ขอบคุณสำหรับการรับชม",
    "ขอบคุณที่ติดตามรับชม",
    "อย่าลืมกดติดตาม",
    "กดไลค์กดแชร์",
    "กดไลก์กดแชร์",
    "ซับไทยโดย",
    "บรรยายไทยโดย",
    "แปลไทยโดย",
    "ซับไตเติ้ลโดย",
    "ซับไตเติลโดย",
    "โปรดติดตามตอนต่อไป",
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "captions by",
    "translated by",
    "amara.org",
)

_NON_LYRIC_ANNOTATION_RE = re.compile(
    r"^\s*[\[\(（［]?\s*(?:"
    r"เพลง|ดนตรี|เสียงเพลง|เสียงดนตรี|เสียงปรบมือ|เสียงหัวเราะ|ความเงียบ|"
    r"music|instrumental|applause|laughter|silence|singing"
    r")\s*[\]\)）］]?\s*$",
    re.IGNORECASE,
)


@dataclass
class _TimedAtom:
    """Atomic word (or whitespace separator) carrying exact projected timestamps."""

    text: str
    start: float
    end: float
    is_space: bool


def tokenize_mv_words(text: str) -> list[str]:
    """Tokenize Thai + English text with PyThaiNLP `newmm` without ever splitting words.

    Guarantees `"".join(tokenize_mv_words(text)) == text` while merging English contractions
    (e.g. `don't`, `I'm`), dependent Thai vowel/tone marks, and attached punctuation.
    """
    if not text:
        return []

    raw_tokens = word_tokenize(text, engine="newmm", keep_whitespace=True)
    if not raw_tokens:
        return []

    # Step 1: Re-join English contractions like ["don", "'", "t"] -> ["don't"]
    contraction_merged: list[str] = []
    idx = 0
    n_raw = len(raw_tokens)
    while idx < n_raw:
        tok = raw_tokens[idx]
        if (
            idx + 2 < n_raw
            and _ASCII_ALPHA_RE.match(tok)
            and raw_tokens[idx + 1] in {"'", "’"}
            and _ASCII_ALPHA_RE.match(raw_tokens[idx + 2])
        ):
            contraction_merged.append(tok + raw_tokens[idx + 1] + raw_tokens[idx + 2])
            idx += 3
            continue
        contraction_merged.append(tok)
        idx += 1

    # Step 2: Attach opening punctuation forward, and dependent Thai marks / closing punct backward
    merged: list[str] = []
    pending_prefix = ""

    for tok in contraction_merged:
        if not tok:
            continue

        if tok.isspace():
            if pending_prefix:
                merged.append(pending_prefix)
                pending_prefix = ""
            if merged and merged[-1].isspace():
                merged[-1] += tok
            else:
                merged.append(tok)
            continue

        if _OPENING_PUNCT_RE.match(tok):
            pending_prefix += tok
            continue

        if pending_prefix:
            tok = pending_prefix + tok
            pending_prefix = ""

        is_contraction_join = (
            bool(merged)
            and not merged[-1].isspace()
            and (
                (_CONTRACTION_HEAD_RE.match(merged[-1]) is not None and bool(re.match(r"^[A-Za-z]", tok)))
                or (bool(re.search(r"[A-Za-z]$", merged[-1])) and _CONTRACTION_TAIL_RE.match(tok) is not None)
            )
        )

        if (
            merged
            and not merged[-1].isspace()
            and (
                is_contraction_join
                or _THAI_DEPENDENT_START_RE.match(tok)
                or _TRAILING_PUNCT_RE.match(tok)
            )
        ):
            merged[-1] += tok
        else:
            merged.append(tok)

    if pending_prefix:
        if merged and not merged[-1].isspace():
            merged[-1] += pending_prefix
        else:
            merged.append(pending_prefix)

    return merged


def _char_acoustic_weight(ch: str) -> float:
    """Assign relative acoustic duration weight to a character for sub-word timing projection."""
    if ch.isspace():
        return 0.0
    if _THAI_COMBINING_MARK_RE.match(ch):
        return 0.15
    if not _SPOKEN_CONTENT_RE.match(ch):
        return 0.2
    return 1.0


def _project_atoms_with_timings(segment: RawSegment) -> list[_TimedAtom]:
    """Project `segment.words` timestamps onto PyThaiNLP word tokens cleanly."""
    text = segment.text.strip()
    if not text:
        return []

    tokens = tokenize_mv_words(text)
    if not tokens:
        return []

    seg_start = max(0.0, float(segment.start))
    seg_end = max(seg_start + 0.05, float(segment.end))

    non_ws_indices = [i for i, ch in enumerate(text) if not ch.isspace()]
    if not non_ws_indices:
        return []

    n_chars = len(text)
    char_starts: list[Optional[float]] = [None] * n_chars
    char_ends: list[Optional[float]] = [None] * n_chars

    # Align non-whitespace characters from segment.words sequentially onto segment.text
    valid_words = [w for w in segment.words if w.word and w.word.strip()]
    if valid_words:
        cursor = 0
        total_non_ws = len(non_ws_indices)
        for w in valid_words:
            w_non_ws = [c for c in w.word if not c.isspace()]
            if not w_non_ws or cursor >= total_non_ws:
                continue

            span_len = min(len(w_non_ws), total_non_ws - cursor)
            matched_positions = non_ws_indices[cursor : cursor + span_len]
            weights = [max(0.1, _char_acoustic_weight(text[p])) for p in matched_positions]
            weight_sum = sum(weights) or 1.0

            w_start = max(0.0, float(w.start))
            w_end = max(w_start, float(w.end))
            w_dur = w_end - w_start

            acc = 0.0
            for pos, wt in zip(matched_positions, weights):
                c_s = w_start + w_dur * (acc / weight_sum)
                acc += wt
                c_e = w_start + w_dur * (acc / weight_sum)
                char_starts[pos] = c_s
                char_ends[pos] = c_e

            cursor += span_len

    # Fill any uncovered non-whitespace characters via smooth acoustic-weight interpolation
    weights_all = [max(0.1, _char_acoustic_weight(text[p])) for p in non_ws_indices]
    total_wt = sum(weights_all) or 1.0

    # Determine effective span if partial words existed
    known_starts = [char_starts[p] for p in non_ws_indices if char_starts[p] is not None]
    known_ends = [char_ends[p] for p in non_ws_indices if char_ends[p] is not None]
    base_start = min(known_starts) if known_starts else seg_start
    base_end = max(max(known_ends), base_start + 0.05) if known_ends else seg_end
    if not known_starts:
        base_start, base_end = seg_start, seg_end

    acc_wt = 0.0
    last_assigned_end = base_start
    for pos, wt in zip(non_ws_indices, weights_all):
        interp_s = base_start + (base_end - base_start) * (acc_wt / total_wt)
        acc_wt += wt
        interp_e = base_start + (base_end - base_start) * (acc_wt / total_wt)
        if char_starts[pos] is None:
            char_starts[pos] = max(last_assigned_end, interp_s)
        if char_ends[pos] is None:
            char_ends[pos] = max(char_starts[pos] or interp_s, interp_e)
        last_assigned_end = char_ends[pos] or interp_e

    # Build _TimedAtom list matching `tokens`
    atoms: list[_TimedAtom] = []
    char_offset = 0
    for tok in tokens:
        tok_len = len(tok)
        span_indices = [
            i
            for i in range(char_offset, char_offset + tok_len)
            if not text[i].isspace() and char_starts[i] is not None
        ]
        char_offset += tok_len

        if tok.isspace() or not span_indices:
            anchor = atoms[-1].end if atoms else base_start
            atoms.append(_TimedAtom(text=tok, start=anchor, end=anchor, is_space=True))
        else:
            first_i = span_indices[0]
            last_i = span_indices[-1]
            a_start = float(char_starts[first_i] or base_start)
            a_end = float(char_ends[last_i] or a_start)
            if a_end < a_start:
                a_end = a_start
            atoms.append(_TimedAtom(text=tok, start=a_start, end=a_end, is_space=False))

    return atoms


def is_hallucinated_segment(segment: RawSegment) -> bool:
    """Return True if an Auto-Transcribe segment looks like an instrumental hallucination."""
    raw = (segment.text or "").strip()
    if not raw:
        return True

    if not _SPOKEN_CONTENT_RE.search(raw):
        return True

    if _NON_LYRIC_ANNOTATION_RE.match(raw):
        return True

    compact_lower = re.sub(r"\s+", " ", raw).strip().lower()
    no_space_lower = re.sub(r"[\s\W_]+", "", raw, flags=re.UNICODE).lower()

    for phrase in _HALLUCINATION_PHRASES:
        phrase_clean = phrase.lower()
        phrase_compact = re.sub(r"\s+", "", phrase_clean)
        if phrase_clean in compact_lower or (phrase_compact and phrase_compact in no_space_lower):
            return True

    # Whisper acoustic confidence gates for silent instrumental sections
    if segment.no_speech_prob >= 0.90:
        return True
    if segment.no_speech_prob >= 0.75 and segment.avg_logprob <= -1.0:
        return True
    if segment.compression_ratio > 2.6:
        return True

    # Detect pathological single-token loops (e.g. "อา อา อา อา อา อา") with low word confidence
    words_only = [t for t in tokenize_mv_words(raw) if not t.isspace()]
    if len(words_only) >= 5 and len(set(w.lower() for w in words_only)) == 1:
        if segment.words:
            avg_prob = sum(w.probability for w in segment.words) / len(segment.words)
            if avg_prob < 0.45:
                return True
        elif segment.avg_logprob < -0.9:
            return True

    return False


def filter_hallucinations(segments: list[RawSegment]) -> list[RawSegment]:
    """Filter instrumental hallucinations out of Auto-Transcribe segments."""
    return [seg for seg in segments if not is_hallucinated_segment(seg)]


def _render_atoms_text(atoms: list[_TimedAtom]) -> str:
    """Join a slice of _TimedAtom items and strip leading/trailing whitespace."""
    return "".join(a.text for a in atoms).strip()


def _atoms_span(atoms: list[_TimedAtom]) -> tuple[float, float]:
    word_atoms = [a for a in atoms if not a.is_space]
    if not word_atoms:
        return (0.0, 0.0)
    return (word_atoms[0].start, word_atoms[-1].end)


def wrap_two_balanced_lines(text: str, max_chars_per_line: int = 42) -> str:
    """Wrap a single cue's text into at most 2 balanced lines without breaking words."""
    clean = " ".join(ln.strip() for ln in text.splitlines() if ln.strip())
    if len(clean) <= max_chars_per_line:
        return clean

    tokens = tokenize_mv_words(clean)
    if len(tokens) <= 1:
        return clean

    best_split: Optional[tuple[float, str, str]] = None
    total_len = len(clean)
    half = total_len / 2.0

    for split_idx in range(1, len(tokens)):
        left = "".join(tokens[:split_idx]).strip()
        right = "".join(tokens[split_idx:]).strip()
        if not left or not right:
            continue

        # Bonus preference for splitting right at a natural whitespace boundary
        at_space = tokens[split_idx - 1].isspace() or tokens[split_idx].isspace()
        overflow = max(0, len(left) - max_chars_per_line) + max(0, len(right) - max_chars_per_line)
        imbalance = abs(len(left) - half) + abs(len(right) - half)
        space_penalty = 0.0 if at_space else 4.5
        score = (overflow * 1000.0) + imbalance + space_penalty

        if best_split is None or score < best_split[0]:
            best_split = (score, left, right)

    if best_split is None:
        return clean

    return f"{best_split[1]}\n{best_split[2]}"


def _partition_atoms_balanced(
    atoms: list[_TimedAtom],
    max_cue_chars: int,
    max_cue_duration: float,
    target_min_chars: int,
) -> list[list[_TimedAtom]]:
    """Partition an atom stream into optimal word-boundary cue slices via dynamic programming.

    Never splits a Thai or English word mid-word, prefers natural whitespace breaks,
    respects `max_cue_chars` & `max_cue_duration`, and avoids tiny orphan fragments.
    """
    # Trim leading/trailing spaces
    start_i = 0
    end_i = len(atoms)
    while start_i < end_i and atoms[start_i].is_space:
        start_i += 1
    while end_i > start_i and atoms[end_i - 1].is_space:
        end_i -= 1

    trimmed = atoms[start_i:end_i]
    if not trimmed:
        return []

    # First, split at significant vocal pauses (>= 0.90s) inside a long segment
    pause_groups: list[list[_TimedAtom]] = []
    cur_group: list[_TimedAtom] = []
    last_word_end: Optional[float] = None

    for atom in trimmed:
        if not atom.is_space and last_word_end is not None and (atom.start - last_word_end) >= 0.90:
            if cur_group:
                pause_groups.append(cur_group)
                cur_group = []
        cur_group.append(atom)
        if not atom.is_space:
            last_word_end = atom.end
    if cur_group:
        pause_groups.append(cur_group)

    final_chunks: list[list[_TimedAtom]] = []
    for group in pause_groups:
        final_chunks.extend(
            _dp_split_single_group(
                atoms=group,
                max_cue_chars=max_cue_chars,
                max_cue_duration=max_cue_duration,
                target_min_chars=target_min_chars,
            )
        )
    return final_chunks


def _dp_split_single_group(
    atoms: list[_TimedAtom],
    max_cue_chars: int,
    max_cue_duration: float,
    target_min_chars: int,
) -> list[list[_TimedAtom]]:
    # Collect word-only indices so split boundaries only occur between words
    word_positions = [idx for idx, a in enumerate(atoms) if not a.is_space]
    m = len(word_positions)
    if m == 0:
        return []

    full_text = _render_atoms_text(atoms)
    s0, e0 = _atoms_span(atoms)
    if len(full_text) <= max_cue_chars and (e0 - s0) <= max_cue_duration:
        return [atoms]

    if m == 1:
        return [atoms]

    target_ideal = max(target_min_chars, int(max_cue_chars * 0.72))

    # dp[w_idx] = (cost, prev_w_idx) for covering word_positions[0 .. w_idx-1]
    inf = float("inf")
    dp_cost: list[float] = [inf] * (m + 1)
    dp_prev: list[int] = [-1] * (m + 1)
    dp_cost[0] = 0.0

    for end_w in range(1, m + 1):
        atom_end_idx = word_positions[end_w - 1] + 1
        for start_w in range(end_w - 1, -1, -1):
            atom_start_idx = word_positions[start_w]
            sub_atoms = atoms[atom_start_idx:atom_end_idx]
            sub_text = _render_atoms_text(sub_atoms)
            char_len = len(sub_text)
            c_start, c_end = _atoms_span(sub_atoms)
            dur = max(0.0, c_end - c_start)

            single_word = (end_w - start_w) == 1
            if not single_word and char_len > max_cue_chars * 2:
                # Pruning: moving start_w further left will only grow char_len
                break

            cost = 18.0  # base per-cue penalty to avoid over-fragmenting

            if char_len > max_cue_chars:
                if single_word:
                    cost += (char_len - max_cue_chars) * 50.0
                else:
                    cost += 10_000.0 + (char_len - max_cue_chars) * 400.0

            if dur > max_cue_duration and not single_word:
                cost += 5_000.0 + (dur - max_cue_duration) * 1_500.0

            # Balance penalty around target_ideal (~26-28 chars for pop_ballad)
            diff = abs(char_len - target_ideal)
            cost += (diff * diff) * 0.35

            if char_len < target_min_chars and m > 1:
                shortfall = target_min_chars - char_len
                cost += (shortfall * shortfall) * 1.8

            # Prefer natural whitespace break at the split boundary (if not end of group)
            if end_w < m:
                next_word_atom_pos = word_positions[end_w]
                has_space_between = any(
                    atoms[k].is_space for k in range(atom_end_idx, next_word_atom_pos)
                )
                if not has_space_between:
                    cost += 9.0

            cand = dp_cost[start_w] + cost
            if cand < dp_cost[end_w]:
                dp_cost[end_w] = cand
                dp_prev[end_w] = start_w

    # Reconstruct optimal slices
    slices: list[list[_TimedAtom]] = []
    cur = m
    while cur > 0:
        prev = dp_prev[cur]
        if prev < 0:
            prev = 0
        a_start = word_positions[prev]
        a_end = word_positions[cur - 1] + 1
        slices.append(atoms[a_start:a_end])
        cur = prev

    slices.reverse()
    return slices


def _merge_tiny_auto_segments(
    segments: list[RawSegment],
    max_cue_chars: int,
    max_duration: float,
    target_min_chars: int,
) -> list[RawSegment]:
    """In Auto-Transcribe mode, merge tiny adjacent vocal fragments within short pauses."""
    if not segments:
        return []

    merged: list[RawSegment] = []
    for seg in segments:
        if not merged:
            merged.append(seg)
            continue

        prev = merged[-1]
        gap = seg.start - prev.end
        combined_text = f"{prev.text.strip()} {seg.text.strip()}".strip()
        combined_dur = seg.end - prev.start

        should_merge = (
            0.0 <= gap <= 0.35
            and (len(prev.text.strip()) < target_min_chars or prev.duration < 1.2)
            and len(combined_text) <= max_cue_chars
            and combined_dur <= max_duration
        )

        if should_merge:
            merged[-1] = RawSegment(
                text=combined_text,
                start=prev.start,
                end=seg.end,
                words=[*prev.words, *seg.words],
                avg_logprob=min(prev.avg_logprob, seg.avg_logprob),
                no_speech_prob=max(prev.no_speech_prob, seg.no_speech_prob),
                compression_ratio=max(prev.compression_ratio, seg.compression_ratio),
            )
        else:
            merged.append(seg)

    return merged


def polish_cue_timings(
    draft_cues: list[SubtitleCue],
    breathing_gap_ms: int = 75,
    min_cue_duration: float = 0.65,
    target_min_duration: float = 2.0,
    max_cue_duration: float = 4.5,
    media_duration: Optional[float] = None,
) -> list[SubtitleCue]:
    """Enforce broadcast MV timing hygiene:
    - ~50–100ms breathing gaps between adjacent cues
    - Zero timestamp overlaps
    - Cap cue duration so instrumental solos/breaks remain 100% silent
    - Clamp to `[0.0, media_duration]` when media_duration is known
    """
    if not draft_cues:
        return []

    gap_sec = max(0.05, min(0.25, breathing_gap_ms / 1000.0))
    hard_cap_dur = max(1.0, max_cue_duration)
    ceil_time = float(media_duration) if (media_duration and media_duration > 0) else float("inf")

    # Sort safely by start time while preserving original order on ties
    ordered = sorted(
        enumerate(draft_cues),
        key=lambda pair: (pair[1].start, pair[0]),
    )
    working = [
        SubtitleCue(
            index=idx + 1,
            start=max(0.0, float(cue.start)),
            end=max(float(cue.start) + 0.08, float(cue.end)),
            text=cue.text.strip(),
        )
        for idx, (_, cue) in enumerate(ordered)
        if cue.text and cue.text.strip()
    ]

    if not working:
        return []

    n = len(working)

    # Pass 1: Cap runaway trailing alignments (keeps instrumental breaks completely silent)
    # and gently pad ultra-brief cues toward readable duration when silent headroom exists.
    for i in range(n):
        cue = working[i]
        if cue.start >= ceil_time and math.isfinite(ceil_time):
            cue.start = max(0.0, ceil_time - 0.30)

        # Cap overly stretched alignment tails
        if (cue.end - cue.start) > hard_cap_dur:
            cue.end = cue.start + hard_cap_dur

        # Determine maximum available end before next cue's start (minus breathing gap)
        next_limit = ceil_time
        if i + 1 < n:
            next_limit = min(next_limit, working[i + 1].start - gap_sec)

        # Estimate comfortable reading duration based on character count (capped by target_min_duration)
        char_count = sum(len(ln) for ln in cue.lines)
        desired_floor = min(
            hard_cap_dur,
            max(min_cue_duration, min(target_min_duration, 0.55 + char_count * 0.075)),
        )

        if (cue.end - cue.start) < desired_floor and next_limit > cue.end:
            cue.end = min(cue.start + desired_floor, next_limit)

        if math.isfinite(ceil_time) and cue.end > ceil_time:
            cue.end = ceil_time

    # Pass 2: Enforce breathing gap (50–100ms) and strict non-overlap in integer milliseconds
    gap_ms = int(round(gap_sec * 1000))
    ceil_ms = int(round(ceil_time * 1000)) if math.isfinite(ceil_time) else None

    starts_ms = [max(0, int(round(c.start * 1000))) for c in working]
    ends_ms = [max(starts_ms[i] + 120, int(round(c.end * 1000))) for i, c in enumerate(working)]

    for i in range(n - 1):
        required_end_limit = starts_ms[i + 1] - gap_ms
        if ends_ms[i] > required_end_limit:
            if required_end_limit - starts_ms[i] >= 220:
                # Trim current cue's tail cleanly to leave exact breathing gap
                ends_ms[i] = required_end_limit
            else:
                # Ultra-fast back-to-back vocal syllables: split boundary cleanly with gap
                # while guaranteeing positive duration and zero overlap.
                min_needed = starts_ms[i] + 150
                ends_ms[i] = min(ends_ms[i], max(min_needed, required_end_limit))
                if starts_ms[i + 1] < ends_ms[i] + gap_ms:
                    max_push = ends_ms[i + 1] - 150
                    pushed = min(ends_ms[i] + gap_ms, max_push)
                    if pushed >= ends_ms[i]:
                        starts_ms[i + 1] = pushed
                    else:
                        # Last-resort midpoint split so cues never overlap
                        mid = (starts_ms[i] + ends_ms[i + 1]) // 2
                        ends_ms[i] = max(starts_ms[i] + 40, mid)
                        starts_ms[i + 1] = max(ends_ms[i], mid)
                        ends_ms[i + 1] = max(starts_ms[i + 1] + 40, ends_ms[i + 1])

    polished: list[SubtitleCue] = []
    for i, cue in enumerate(working):
        s_ms = starts_ms[i]
        e_ms = ends_ms[i]
        if ceil_ms is not None and ceil_ms > 100:
            if e_ms > ceil_ms:
                e_ms = ceil_ms
            if s_ms >= e_ms:
                s_ms = max(0, e_ms - 80)
        if i > 0:
            prev_e_ms = int(round(polished[-1].end * 1000))
            if s_ms < prev_e_ms:
                s_ms = prev_e_ms
        if e_ms <= s_ms:
            e_ms = s_ms + 80

        polished.append(
            SubtitleCue(
                index=len(polished) + 1,
                start=s_ms / 1000.0,
                end=e_ms / 1000.0,
                text=cue.text,
            )
        )

    return polished


def format_segments_to_mv_cues(
    segments: list[RawSegment],
    options: Optional[ProcessingOptions] = None,
    is_lyrics_guided: bool = False,
    media_duration: Optional[float] = None,
) -> list[SubtitleCue]:
    """Convert raw aligned or transcribed segments into broadcast-ready Thai/Bilingual MV cues."""
    opts = options or ProcessingOptions()
    preset = get_preset_spec(opts.preset)

    max_lines = preset.max_lines
    max_chars_line = opts.resolved_max_chars()
    max_cue_chars = max_chars_line * max_lines
    max_dur = opts.max_cue_duration if opts.max_cue_duration > 0 else preset.max_duration

    working_segments = list(segments)
    if not is_lyrics_guided and opts.suppress_hallucinations:
        working_segments = filter_hallucinations(working_segments)

    if not working_segments:
        return []

    if not is_lyrics_guided:
        working_segments = _merge_tiny_auto_segments(
            segments=working_segments,
            max_cue_chars=max_cue_chars,
            max_duration=max_dur,
            target_min_chars=preset.target_min_chars,
        )

    draft_cues: list[SubtitleCue] = []

    for seg in working_segments:
        # Support explicit dual-line bilingual notation ("ไทย // English") when 2 lines allowed
        if max_lines >= 2 and " // " in seg.text:
            bi_parts = [p.strip() for p in seg.text.split(" // ", 1) if p.strip()]
            if len(bi_parts) == 2 and all(len(p) <= max_chars_line + 6 for p in bi_parts):
                draft_cues.append(
                    SubtitleCue(
                        index=len(draft_cues) + 1,
                        start=seg.start,
                        end=max(seg.start + 0.2, seg.end),
                        text="\n".join(bi_parts),
                    )
                )
                continue

        atoms = _project_atoms_with_timings(seg)
        if not atoms:
            continue

        atom_chunks = _partition_atoms_balanced(
            atoms=atoms,
            max_cue_chars=max_cue_chars,
            max_cue_duration=max_dur,
            target_min_chars=preset.target_min_chars,
        )

        for chunk in atom_chunks:
            chunk_text = _render_atoms_text(chunk)
            if not chunk_text:
                continue
            c_start, c_end = _atoms_span(chunk)
            if max_lines >= 2 and len(chunk_text) > max_chars_line:
                formatted_text = wrap_two_balanced_lines(
                    chunk_text,
                    max_chars_per_line=max_chars_line,
                )
            else:
                formatted_text = chunk_text

            draft_cues.append(
                SubtitleCue(
                    index=len(draft_cues) + 1,
                    start=c_start,
                    end=max(c_start + 0.12, c_end),
                    text=formatted_text,
                )
            )

    # In Rap / Fast Bars preset, pair ultra-short consecutive single-line bars if tightly connected
    if max_lines >= 2 and not is_lyrics_guided and len(draft_cues) >= 2:
        paired: list[SubtitleCue] = []
        idx = 0
        while idx < len(draft_cues):
            curr = draft_cues[idx]
            if idx + 1 < len(draft_cues):
                nxt = draft_cues[idx + 1]
                gap = nxt.start - curr.end
                combined_dur = nxt.end - curr.start
                if (
                    curr.line_count == 1
                    and nxt.line_count == 1
                    and len(curr.text) <= max_chars_line
                    and len(nxt.text) <= max_chars_line
                    and 0.0 <= gap <= 0.25
                    and combined_dur <= max_dur
                    and curr.duration < 1.6
                ):
                    paired.append(
                        SubtitleCue(
                            index=len(paired) + 1,
                            start=curr.start,
                            end=nxt.end,
                            text=f"{curr.text}\n{nxt.text}",
                        )
                    )
                    idx += 2
                    continue
            paired.append(curr)
            idx += 1
        draft_cues = paired

    return polish_cue_timings(
        draft_cues=draft_cues,
        breathing_gap_ms=opts.breathing_gap_ms,
        min_cue_duration=opts.min_cue_duration,
        target_min_duration=preset.target_min_duration,
        max_cue_duration=max_dur,
        media_duration=media_duration,
    )
