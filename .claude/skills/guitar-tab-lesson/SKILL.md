---
name: guitar-tab-lesson
description: Generates a section-organized guitar tab from a YouTube guitar lesson/tutorial/breakdown video — the kind where a creator talks through a song and demonstrates each part multiple times before moving on. Unlike the plain guitar-tab skill (which transcribes one continuous clip), this deduplicates repeated demonstrations and labels sections (intro/verse/chorus/bridge/etc) using the video's own captions. Use this when the user mentions a lesson video, tutorial, breakdown, "how to play" video, someone teaching/walking through a song, or wants a tab organized by song section rather than a straight linear transcription. Trigger on phrasing like "tab out this lesson," "break down the sections," or a YouTube link described as a tutorial — not on a plain "make a tab from this video" request, which is the guitar-tab skill's job.
---

# Guitar Tab Generator — Lesson Video Mode

Tabs out a YouTube guitar-lesson video: talking interspersed with repeated demonstrations of the same riff/chord/section before moving to the next part. The output is organized by song section (Intro / Verse / Chorus / etc), each showing only the best take — not every repeat the instructor played. Currently **YouTube-only** (this mode needs the video's captions, which local audio files don't have).

This shares its underlying toolkit with the plain `guitar-tab` skill (`tab_pipeline_v2.py`) but is a genuinely different workflow — don't use this for a normal "make a tab from this clip" request, use the `guitar-tab` skill for that instead.

## Two phases — same split as `guitar-tab`, one addition

- **Local phase** (`lesson_pipeline.py`, run via `tabenv`, on the user's Mac): same heavy-ML constraints as the plain pipeline (Demucs/torch, Basic Pitch/tensorflow+onnx can't run in a cloud sandbox), plus captions are fetched here too since that's also a `yt-dlp`/network operation.
- **This phase** (reasoning — everything below): pure `pandas`/`numpy`/text-processing, runs anywhere including a Cowork sandbox.

**If you can't reach `~/venvs/tabenv`**: check for `handoff/<title>/` (Step 0). If missing, tell the user to run:

```
~/venvs/tabenv/bin/python3 lesson_pipeline.py "<youtube-url>" <title>
```

Note there's no `--start-seconds`/trim option here, deliberately — this mode needs the *whole* video for section/repeat detection to have full context, unlike the plain pipeline where a clip is normal.

## Step 0: Check for the handoff bundle

```python
from pathlib import Path
import json
handoff_dir = Path("handoff") / title
notes_csv = handoff_dir / "notes.csv"
captions_json = handoff_dir / "captions.json"
meta = json.loads((handoff_dir / "meta.json").read_text()) if (handoff_dir / "meta.json").exists() else None
```

If `notes.csv` and `captions.json` both exist, proceed. If only `notes.csv` exists (no `captions.json`, or `meta["mode"] != "lesson"`), the bundle was made by the *plain* `tab_pipeline_v2.py` local phase, not this one — tell the user to rerun with `lesson_pipeline.py` for this title. If `meta.json` says captions.json is present but empty, the video had no captions available — tell the user this mode can't do section detection without them, and suggest the plain `guitar-tab` skill instead.

## Step 1: Load notes and captions (mechanical)

```python
from tab_pipeline_v2 import load_notes
import json
df = load_notes(notes_csv)
captions = json.loads(captions_json.read_text())
```

Note: YouTube's raw auto-caption format is cascading/overlapping (each cue progressively reveals word-by-word), so `captions` will have many more entries than a cleaned-up transcript view would show, often with near-duplicate text at close timestamps. This is expected, not a parsing bug — keyword-spotting below handles it fine since redundant hits just cluster around the same real moment.

## Step 2: Infer tuning **(judgment call)** — same as `guitar-tab`

Default `STANDARD_TUNING`; a recurring low pedal tone below it (dozens of occurrences, not a one-off) signals an alternate tuning. State your inference with a confidence level.

## Step 3: Use the key estimate **(judgment call)** — same as `guitar-tab`

`meta["key_estimate"]` is a soft signal for chord-naming confidence, not a note filter.

## Step 4: Find section and repeat candidates from captions (mechanical + judgment)

```python
from lesson_pipeline import find_keyword_cues, SECTION_KEYWORDS, REPEAT_KEYWORDS
section_hits = find_keyword_cues(captions, SECTION_KEYWORDS)
repeat_hits = find_keyword_cues(captions, REPEAT_KEYWORDS)
```

These are **candidates, not answers**. A caption saying "chorus" in passing isn't the same as a dedicated chorus-teaching segment; "again" could be casual filler. Read through the actual matched text (not just the keyword) and use judgment to build a real section map: roughly, which time ranges are the instructor actively teaching/demonstrating "intro," which are "verse," etc, and within each, where does narration suggest a new take of the same material starts (phrases like "again," "same thing," "one more time," "from the top").

## Step 5: Tighten boundaries with note density (mechanical, judgment in application)

```python
from lesson_pipeline import note_density
density = note_density(df, window_s=5.0)
```

Caption timestamps mark when something was *said*, not necessarily exactly when playing starts/stops. Use near-zero-density windows to trim talking-only stretches off the edges of a candidate take, and to sanity-check that a caption-flagged "take" region actually contains real playing (not just a mention with no demonstration).

## Step 6: Group takes and pick the best one per group (mechanical scoring, judgment for the final pick)

```python
from lesson_pipeline import pitch_sequence, sequence_similarity
seq_a = pitch_sequence(df, take_a_start, take_a_end)
seq_b = pitch_sequence(df, take_b_start, take_b_end)
similarity = sequence_similarity(seq_a, seq_b)  # 1.0 = identical, 0.0 = unrelated
```

For each section, compare candidate takes (as segmented in Steps 4-5) pairwise. High similarity (rough guide: >0.6-0.7, but use judgment — short sequences are noisier) confirms they're repeats of the same material. Within a confirmed group, pick the best single take to keep — generally the most complete (fewest gaps, closest to full note coverage of what the group represents) and clearest single pass, not necessarily the first or last one shown. If the instructor explicitly does one normal-speed and one slow-speed pass of the same part, it's fine to keep both if they're both useful, labeled accordingly — this isn't a strict "always exactly one take survives" rule, just "don't tab the same material five times over."

## Step 7: Fret assignment, harmonics, chords (mechanical) — same functions as `guitar-tab`, called per selected take

```python
from tab_pipeline_v2 import filter_notes, flag_octave_overtones, fret_notes, flag_harmonics, label_chords, render_tab_ascii

take_df = filter_notes(df[(df.start_time_s >= take_start) & (df.start_time_s < take_end)], tuning=inferred_tuning)
take_df = flag_octave_overtones(take_df)  # adds 'likely_overtone' column — candidate flag, not a filter
fretted = fret_notes(take_df, tuning=inferred_tuning)
flag_harmonics(fretted)
chords = label_chords(fretted)
```

`flag_octave_overtones` marks notes sitting exactly 1 or 2 octaves above a near-simultaneous, comparably-loud lower note — the 2nd/4th harmonic signature of harmonic-rich amp compression ("bloom"), not necessarily an independently played note. It doesn't remove anything (deliberate octave-doubled voicings are a real technique too) — during the review pass, decide per-flag whether it reads as real amp/harmonic content or noise worth excluding. Trust it more when there's independent reason to expect a compression-heavy amp on the source (e.g. the user describes the amp's rectifier/filter-cap/sag characteristics, or mentions effects like tremolo that could also affect onset/volume detection — worth naming that uncertainty rather than attributing everything to one cause).

Same review-pass judgment applies as in the plain skill (bleed-like chords, high-fret drift, ambiguous intervals, now also overtone flags) — do this per section/take, not once for the whole video.

## Step 8: Render each section (mechanical)

```python
tab_text = render_tab_ascii(fretted, string_labels, chunk=12, chord_labels=chords)
```

Timestamps in each block refer to the *original video's* timeline (not renormalized to 0), so they still work for syncing back to the source — this matters more here than in the plain skill, since a "Verse" section's best take might start at 18:17 into the video, not at the top.

## Step 9: Gear recommendation (always include) — same as `guitar-tab`

Read `gear.md`, same reasoning process, same tuning cross-check.

## Step 10: Assemble and write the output

```markdown
# [Song title / source] — Lesson Breakdown

Tuning: [inferred tuning] ([confidence] — [why])
Key estimate: [key] (correlation [X.XX])

## Intro
[rendered tab for the selected best take, with its own [m:ss.s] timestamps]

## Verse
[...]

## Chorus
[...]

Notes:
- [dropped/deduped take timestamps, for reference — e.g. "the instructor also demonstrated this part at 4:36 and 6:21; this section uses the 20:04 slow take as the clearest full pass"]
- [flagged harmonics, likely-overtone notes worth mentioning, uncertain passages, tuning rationale]

Gear recommendation: [pairing + rationale + confidence level]
```

Write to the same Obsidian vault path pattern as the plain skill: `~/Dropbox/Obsidian/Tab Notes/2. Areas/Music/Songs/<filename>.md` (or the project folder if the sandbox can't reach it).

## What this skill is honest about

- Section and repeat detection both start from **candidates**, not ground truth — caption quality varies (auto-captions especially), and the keyword lists are starting points. Always read the actual matched text before trusting a boundary.
- Picking "the best take" among a group of repeats is a judgment call informed by similarity scores and note density, not a hard rule — say which take you picked and roughly why.
- Everything the plain `guitar-tab` skill is honest about (fret-assignment drift on long high-fret runs, no beat-grid/exact rhythm, reasoned-not-measured gear recommendations) applies here too, per selected take.
