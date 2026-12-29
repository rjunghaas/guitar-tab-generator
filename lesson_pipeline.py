"""Lesson-video mode: tabs out YouTube guitar-lesson/tutorial videos, which
mix talking with repeated demonstrations of the same part, into a tab
organized by song section (intro/verse/chorus/etc) with only the best take
of each part — instead of one continuous linear transcription.

Imports everything reusable from tab_pipeline_v2.py rather than duplicating
it; never modifies that file. Currently YouTube-only (lesson videos need
captions, which local files don't have).

Same two-phase split as tab_pipeline_v2.py:
- Local phase (this file's run_local_phase_lesson): needs tabenv, same as
  before, plus a captions fetch (still a yt-dlp/network operation).
- Reasoning phase (find_keyword_cues, note_density, sequence_similarity,
  etc): pure pandas/numpy/text-processing, safe to run in a Cowork sandbox
  with no heavy ML install, same as tab_pipeline_v2.py's reasoning-side
  functions.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

from tab_pipeline_v2 import (
    is_url, download_audio, probe_duration, separate_stems, transcribe, estimate_key,
)

# Keywords are matched as case-insensitive substrings against caption text.
# These are starting points, not exhaustive — the agent reviewing the results
# should treat matches as candidates to confirm, not final answers (a caption
# saying "again" could be casual filler, not a real repeat marker).
SECTION_KEYWORDS = [
    "intro", "verse", "chorus", "pre-chorus", "prechorus", "bridge",
    "outro", "solo", "riff", "hook", "turnaround",
]
REPEAT_KEYWORDS = [
    "again", "one more time", "from the top", "same thing", "one more",
    "let's do the whole thing", "so here it is", "once again", "let's do it",
]


def download_captions(youtube_url: str, out_dir: Path, lang: str = "en") -> Path | None:
    """Fetch auto-generated (or manual) captions via yt-dlp — text only, no
    audio/video download. Returns the .vtt path, or None if the video has no
    captions available in `lang`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "yt-dlp", "--write-auto-sub", "--sub-lang", lang, "--sub-format", "vtt",
        "--skip-download", "-o", str(out_dir / "captions.%(ext)s"), youtube_url,
    ], check=True)
    # Don't assume yt-dlp's exact output filename pattern — glob for whatever
    # it actually produced (learned from Basic Pitch's naming being similarly
    # worth double-checking rather than assumed).
    matches = list(out_dir.glob("captions*.vtt"))
    return matches[0] if matches else None


def parse_vtt(vtt_path: Path) -> list[dict]:
    """Parse a WebVTT captions file into [{'start': seconds, 'end': seconds,
    'text': str}, ...]. YouTube's auto-caption VTT often has cascading/
    overlapping near-duplicate cues (each line fades in progressively) —
    this doesn't try to fully clean that up, just extract usable text with
    timestamps; keyword-spotting downstream is tolerant of some repetition."""
    time_re = re.compile(r"(\d+):(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+):(\d+):(\d+)[.,](\d+)")

    def to_seconds(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

    entries = []
    lines = vtt_path.read_text().splitlines()
    i = 0
    while i < len(lines):
        m = time_re.match(lines[i].strip())
        if m:
            h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
            start, end = to_seconds(h1, m1, s1, ms1), to_seconds(h2, m2, s2, ms2)
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip():
                text_lines.append(re.sub(r"<[^>]+>", "", lines[i]).strip())  # strip VTT tags
                i += 1
            text = " ".join(t for t in text_lines if t)
            if text:
                entries.append({"start": start, "end": end, "text": text})
        else:
            i += 1
    return entries


def find_keyword_cues(captions: list[dict], keywords: list[str]) -> list[dict]:
    """Find caption entries containing any of the given keywords. Returns
    candidates for the agent to interpret, not final section/repeat
    boundaries — e.g. "chorus" mentioned in passing isn't the same as a
    dedicated chorus teaching segment."""
    hits = []
    for entry in captions:
        text_lower = entry["text"].lower()
        matched = [kw for kw in keywords if kw in text_lower]
        if matched:
            hits.append({"start": entry["start"], "text": entry["text"], "matched": matched})
    return hits


def note_density(df: pd.DataFrame, window_s: float = 5.0) -> list[dict]:
    """Note-onset count in sliding windows across the whole transcription —
    near-zero windows are likely talking-only stretches, useful for tightening
    caption-derived boundaries to where playing actually starts/stops."""
    if df.empty:
        return []
    end_time = df.end_time_s.max()
    windows, t = [], 0.0
    while t < end_time:
        count = int(((df.start_time_s >= t) & (df.start_time_s < t + window_s)).sum())
        windows.append({"start": t, "end": t + window_s, "note_count": count})
        t += window_s
    return windows


def pitch_sequence(df: pd.DataFrame, start: float, end: float) -> list[int]:
    """Ordered sequence of pitch classes (0-11) played within [start, end)."""
    window = df[(df.start_time_s >= start) & (df.start_time_s < end)].sort_values("start_time_s")
    return [int(p) % 12 for p in window.pitch_midi]


def sequence_similarity(seq_a: list[int], seq_b: list[int]) -> float:
    """Similarity between two pitch-class sequences via normalized edit
    distance (Levenshtein). 1.0 = identical, 0.0 = nothing in common. Used to
    confirm/refine take groupings the caption cues already suggested — not
    to do open-ended discovery across the whole video from scratch."""
    if not seq_a or not seq_b:
        return 0.0
    n, m = len(seq_a), len(seq_b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return 1 - dp[n][m] / max(n, m)


def run_local_phase_lesson(youtube_url: str, title: str) -> Path:
    """Local phase for lesson-video mode — must run via tabenv, same heavy-ML
    constraints as tab_pipeline_v2.run_local_phase(). Downloads the FULL
    video (no trim — a lesson needs its whole context for section/repeat
    detection), plus captions, which tab_pipeline_v2.py's mode doesn't fetch.

    Writes handoff/<title>/{notes.csv, meta.json, captions.json} — same
    location/shape as the existing pipeline's handoff bundle, with one extra
    file and a "mode": "lesson" marker in meta.json.
    """
    if not is_url(youtube_url):
        raise ValueError("lesson_pipeline.py currently only supports YouTube URLs (captions require one)")

    base = Path("tab-pipeline-run")
    wav = download_audio(youtube_url, base / "input" / f"{title}.wav", start_seconds=None)  # full video
    duration = probe_duration(wav)

    other_stem = separate_stems(wav, base / "stems")
    midi_dir = base / "midi" / title
    transcribe(other_stem, midi_dir)
    notes_csv = midi_dir / f"{other_stem.stem}_basic_pitch.csv"

    key, correlation = estimate_key(other_stem)

    vtt_path = download_captions(youtube_url, base / "captions" / title)
    captions = parse_vtt(vtt_path) if vtt_path else []

    handoff_dir = Path("handoff") / title
    handoff_dir.mkdir(parents=True, exist_ok=True)
    (handoff_dir / "notes.csv").write_text(notes_csv.read_text())
    (handoff_dir / "captions.json").write_text(json.dumps(captions, indent=2))
    meta = {
        "source": youtube_url,
        "title": title,
        "duration_s": duration,
        "key_estimate": {"key": key, "correlation": correlation},
        "mode": "lesson",
    }
    (handoff_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Lesson local phase done. Handoff bundle: {handoff_dir.resolve()}")
    print(f"  notes.csv ({len(notes_csv.read_text().splitlines())} lines)")
    if captions:
        print(f"  captions.json ({len(captions)} entries)")
    else:
        print("  captions.json is EMPTY — no captions found for this video. "
              "Section/repeat detection will have nothing to work from.")
    return handoff_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="YouTube URL (lesson mode is YouTube-only — needs captions)")
    parser.add_argument("title")
    args = parser.parse_args()
    run_local_phase_lesson(args.url, args.title)
