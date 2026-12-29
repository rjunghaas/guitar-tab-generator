# Guitar Tab Generator

Turns a YouTube video, a local audio file, or a full YouTube guitar-lesson video into a guitar tab, written as Markdown into your Obsidian vault — complete with a rough chord-progression reference and a guitar/amp recommendation drawn from your own gear collection.

There are **two pipelines**:

- **Song/clip pipeline** (`tab_pipeline_v2.py` + the `guitar-tab` skill) — transcribes a YouTube video (optionally trimmed to a timestamp) or a local audio file as one continuous tab.
- **Lesson-video pipeline** (`lesson_pipeline.py` + the `guitar-tab-lesson` skill) — for YouTube lesson/tutorial videos where a creator talks and demonstrates the same part multiple times. Uses the video's captions to label sections (intro/verse/chorus/etc) and deduplicate repeated takes, so you get one clean tab per section instead of every repeat played.

Both share the same underlying toolkit and the same two-phase design (see Architecture below).

## Setup (new machine / a friend trying this out)

1. **Prerequisites**: Python 3.12, `ffmpeg` (`brew install ffmpeg` on macOS), and a Cowork account with access to this project folder. This has been built and tested on macOS — other platforms will likely need `ffmpeg`/venv path adjustments, untested.

2. **Get the project files** — you need all of these in one folder:
   - `tab_pipeline_v2.py`, `lesson_pipeline.py`
   - `.claude/skills/guitar-tab/SKILL.md`, `.claude/skills/guitar-tab-lesson/SKILL.md`
   - `gear.md`, `README.md`, `tabenv-env-requirements.txt`

3. **Edit `gear.md` to describe *your own* guitar/amp collection.** The gear-recommendation step runs on every tab automatically — if you leave the original file as-is, you'll get recommendations for gear you don't own. A blank or minimal `gear.md` is fine if you don't want this feature; the skill will just have less to work with.

4. **Create the venv and install dependencies:**
   ```bash
   python3 -m venv ~/venvs/tabenv
   ~/venvs/tabenv/bin/pip install --upgrade pip
   ~/venvs/tabenv/bin/pip install -r tabenv-env-requirements.txt
   ```
   The requirements file already pins the versions needed to avoid three real compatibility issues we hit building this (a `setuptools`/`pkg_resources` conflict, a TensorFlow model-loading failure, a `scipy` API removal) — you shouldn't need to rediscover any of that; `tab_pipeline_v2.py` handles the rest internally.

5. **Smoke-test the install:**
   ```bash
   ~/venvs/tabenv/bin/python3 -c "import demucs, basic_pitch, librosa, yt_dlp; print('ok')"
   ```

6. **Vault path**: both `SKILL.md` files currently point at `~/Dropbox/Obsidian/Tab Notes/2. Areas/Music/Songs/` — that's the original author's path, not yours. If Cowork's sandbox can't reach it (likely, on your machine), it already falls back to writing the tab into the project folder instead and telling you where — so this isn't a blocker, just something to know. Edit the path in the `SKILL.md` files if you want it going straight to your own vault.

7. Point Cowork at your copy of the project folder and try one of the example prompts below.

## Pipeline A: Song / clip

### Local phase (run on your Mac, plain terminal — no Claude session needed)

```bash
# YouTube, optionally trimmed to a timestamp
~/venvs/tabenv/bin/python3 tab_pipeline_v2.py "https://youtu.be/VIDEO_ID?t=90" MySong

# Local audio file
~/venvs/tabenv/bin/python3 tab_pipeline_v2.py "/path/to/song.mp3" MySong
```

- `?t=SECONDS` (or `?t=1m20s`) trims from that point to the end of the track. Override with `--start-seconds N`, which also works for local files.
- Output: `handoff/MySong/{notes.csv, meta.json}`. Takes a few minutes (Demucs + Basic Pitch); only needs to run once per song.

### Cowork phase — example prompts

```
Make a tab for MySong.
```
```
Use the guitar-tab skill to generate a tab for MySong. I'd like it a whole step
down for singing — recommend a capo if that's simpler than re-fretting.
```

The skill picks up from `handoff/MySong/`, does tuning inference, noise filtering, fret assignment, chord labeling, and gear recommendation, then writes the tab to your vault (or the project folder, per the fallback above).

## Pipeline B: Lesson video

### Local phase

```bash
~/venvs/tabenv/bin/python3 lesson_pipeline.py "https://www.youtube.com/watch?v=VIDEO_ID" MyLesson
```

- **YouTube only** (needs the video's captions — local files don't have them).
- **No trimming option, deliberately** — this mode needs the whole video for section/repeat detection to have full context.
- Output: `handoff/MyLesson/{notes.csv, meta.json, captions.json}`. Takes longer than Pipeline A (same audio processing, plus a captions fetch).

### Cowork phase — example prompts

```
Use the guitar-tab-lesson skill to tab out MyLesson, organized by section with the
repeated demonstrations deduplicated.
```

For cases needing extra context the skill can't infer on its own — e.g. the instructor states an alternate tuning, or you want the tab written for a different (but musically-equivalent) tuning+capo setup than what's actually being played:

```
Use the guitar-tab-lesson skill to tab out MyLesson.

Tuning notes — use these rather than inferring tuning from the pitch data:
- The video's actual tuning is [X], confirmed by the instructor in the captions.
- I want the tab written for [Y tuning] with a capo on fret [N] instead, since [reason].
  [Y tuning + capo N] produces the same sounding pitches as [X], so use this tuning
  dict for fret_notes(): {1: .., 2: .., 3: .., 4: .., 5: .., 6: ..}
- Use these string labels: {1: '..', 2: '..', 3: '..', 4: '..', 5: '..', 6: '..'}
- Label the tab "[Y tuning], Capo [N]" and note that fret numbers are relative to
  the capo, not the nut.
```

(This was validated on a real lesson video — Open E tuning, rewritten for Open D + capo 2 to reduce neck tension, since that combination produces identical sounding pitches to Open E. The math: transposing an open tuning up by capo position and calling it a differently-named tuning only works when the semitone shift matches — worth double-checking the interval math for any other tuning pair before reusing this pattern.)

## Files in this project

| File | Purpose |
|---|---|
| `tab_pipeline_v2.py` | Core pipeline toolkit + Pipeline A's local-phase CLI. Both pipelines import from here. |
| `lesson_pipeline.py` | Pipeline B's local-phase CLI + lesson-specific reasoning functions (captions, keyword-spotting, dedup). Imports from `tab_pipeline_v2.py`, never modifies it. |
| `.claude/skills/guitar-tab/SKILL.md` | Cowork-side workflow for Pipeline A |
| `.claude/skills/guitar-tab-lesson/SKILL.md` | Cowork-side workflow for Pipeline B |
| `gear.md` | Your guitar/amp collection, with specific modifications — replace with your own before testing |
| `tabenv-env-requirements.txt` | Pinned dependencies for the local-phase venv |
| `handoff/<title>/` | Per-song handoff bundle — `notes.csv` + `meta.json` (both pipelines), plus `captions.json` (Pipeline B only). The only artifacts that need to cross from the local phase to Cowork. |

## Architecture

### Why two phases?

Cowork runs in a cloud sandbox — a different OS and CPU architecture (Linux/aarch64) from your Mac. The heavy audio-ML stack (Demucs/torch, Basic Pitch/tensorflow+onnx) is compiled for macOS in `~/venvs/tabenv` and simply can't execute there, and YouTube downloads from cloud-provider IPs are unreliable regardless. So both pipelines split along the same fault line:

- **Local phase** — everything needing compiled ML dependencies: `yt-dlp`/`ffmpeg` (ingest, +captions for Pipeline B), Demucs (stem separation), Basic Pitch (note transcription), `librosa` (key estimation, and tempo estimation for Pipeline A — see below).
- **Cowork phase** — everything downstream is pure `pandas`/`numpy`/text-processing: noise filtering, fret assignment, harmonic/chord labeling, rendering, transposition math, gear reasoning, and (Pipeline B only) caption keyword-spotting, note-density segmentation, take-similarity dedup.

This also keeps Cowork's context clean — none of the verbose ML pipeline output (progress bars, model warnings) needs to be read into that session, only the small handoff bundle.

### Pipeline A stages

```
YouTube URL / local audio file
    │  (local phase — tabenv)
    ▼
yt-dlp / ffmpeg  →  wav (trimmed)
    ▼
Demucs           →  isolated "other" stem (usually where guitar ends up)
    ▼
Basic Pitch      →  notes.csv (start, end, pitch, velocity)
    ▼
librosa          →  key estimate (soft signal, written to meta.json)
librosa          →  tempo estimate (BPM + confidence, run on the full pre-separation
                     mix rather than the isolated stem — drums/rhythm section give a
                     much stronger beat signal; written to meta.json)
    │
    │  handoff/<title>/{notes.csv, meta.json}
    ▼
    │  (Cowork phase — pandas/numpy only)
    ▼
load_notes           →  parse the CSV
infer tuning          →  judgment call: standard, or a recurring low pedal tone signals Drop D etc.
filter_notes          →  drop statistical outliers + physically-impossible notes for the tuning
fret_notes            →  idiomatic string/fret assignment (minimizes hand-position movement,
                          open strings are "free", barre chords rewarded when notes genuinely
                          converge on one fret, small nudge toward staying on adjacent strings);
                          a constrained search per chord, not per-note
flag_harmonics        →  flags isolated short notes on frets 5/7/12/19
review pass           →  judgment call: bleed-like chords, high-fret drift, ambiguous intervals
label_chords          →  rough chord-progression reference from a rolling pitch-class window
render_tab_ascii       →  ASCII tab with [m:ss.s] sync timestamps + chord labels
transpose (if asked)  →  capo suggestion (up) or recompute+re-fret (down)
gear recommendation   →  reads gear.md, reasons about tone match + tuning compatibility
    ▼
Final markdown → Obsidian vault
```

### Pipeline B additions (on top of the same core)

```
YouTube URL (whole video, no trim)
    │  (local phase — tabenv)
    ▼
... same ingest/Demucs/Basic Pitch/librosa as Pipeline A ...
yt-dlp --write-auto-sub  →  captions.json (raw, cascading VTT — expected, not a bug)
    │
    │  handoff/<title>/{notes.csv, meta.json, captions.json}
    ▼
    │  (Cowork phase — pandas/numpy + text processing only)
    ▼
find_keyword_cues     →  candidate section labels (intro/verse/chorus) + repeat markers
                          ("again", "one more time") from the captions — candidates for
                          the agent to interpret, not final answers
note_density           →  tightens caption-approximate boundaries to where playing
                          actually starts/stops
sequence_similarity    →  confirms/refines which candidate takes are repeats of the
                          same material, so only the best one gets kept
    ▼
... same fret_notes/flag_harmonics/label_chords/render_tab_ascii/gear rec as Pipeline A,
    run per selected best-take instead of once over the whole linear timeline ...
    ▼
Final markdown, organized by section → Obsidian vault
```

### Key design decisions

- **Tempo estimate, but still no beat-grid.** `estimate_tempo()` (Pipeline A only, `librosa.beat.beat_track`) gives one overall BPM for practice/metronome reference, with a confidence label (High/Medium/Low) based on how consistent the detected beat spacing is — but this is a single summary number, not rhythm quantization. Full measure/bar-line notation was deliberately deferred: automated beat-tracking is fragile on expressive, non-metronomic playing, and a wrong grid can look more precise while being less faithful than no grid at all. A rough BPM is far more forgiving of that fragility than trying to precisely locate every beat would be, which is why adding it doesn't reopen the beat-grid question. Deliberately scoped to Pipeline A: a lesson video mixes talking, slow demo passes, and full-speed playing, so one beat-tracked number across the whole video would be far less meaningful than it is for a single trimmed clip — left out of Pipeline B rather than presented with false confidence.
- **No Chordino.** Chord identification is done directly from the transcribed notes (pitch-class-set matching against chord templates) rather than a separate audio-based chord-recognition pass — more precise here since we have exact discrete pitches, and Chordino struggles on arpeggiated/fingerpicked material.
- **Fret assignment is a constrained search, not a greedy per-note pick.** Chords are assigned as a whole (no two simultaneous notes share a string), scored by hand-position continuity, open strings costing nothing, with a reward for barre chords (multiple notes genuinely converging on one fret) and a small nudge toward strings adjacent to whichever were just played. Three real bugs here were found and fixed via testing against actual recordings, not just reasoning: (1) an unresolvable string collision could wrongly zero out an entire chord instead of just the one colliding note; (2) an early version of the barre reward could talk a note into abandoning an available open string just to match a neighboring fret with no real barre justification — fixed by excluding any note that *could* be open from ever counting toward the reward; (3) on a riff that stays on the inner strings, the pure fret-distance heuristic kept reaching for the high e string since a couple of its pitches happen to sit at a low fret there — fixed with a small string-adjacency cost, fretted notes only, that discourages jumping to a distant string purely because its raw fret number is lower.
- **Chord identification includes augmented chords and (dormant) slash-chord notation.** `CHORD_TEMPLATES` covers augmented chords (`aug`) alongside the standard set. Slash-chord/inversion detection (`match_chord()` accepts a bass pitch class and renders e.g. "D/F#") exists but isn't wired into `label_chords()` by default — tested against real reference tabs with genuine slash chords (`D/F#`, `Am/E`, `C/G`, `Am7/G`) and it matched them correctly, but the naive "lowest sounding pitch differs from the computed root" signal also fires on ordinary chord voicings that just happen to have an open string ringing below the root (a `Gadd9` voiced with an open A string, for example) — on solo guitar this turned out to be the common case, not the exception, so it over-triggered on 57-83% of all slices across every test song, even after trying both a "must still be sounding right now" filter and a minimum-sustain-duration threshold (still 14-32% at a strict 0.7s cutoff). This needs a real redesign (e.g. actual bass-line pattern detection) before it's worth turning back on, not another parameter tweak — same category as the chord-window-timing issue below, and confirmed via three genuinely different songs that it isn't a small-sample artifact.
- **Tuning and chords are inferred, not assumed** — but a directly-stated fact (the instructor says the tuning on camera) always overrides inference; Pipeline B's captions make this available more often than Pipeline A's pitch-only data.
- **Lesson-mode dedup leans on the video's own narration first, pitch-similarity second.** Rather than trying to discover repeats from audio pattern-matching alone, keyword cues ("again," "same thing") narrow down *candidate* repeat groups cheaply; pitch-sequence similarity then confirms/refines those candidates rather than doing open-ended matching across the whole video.

## Multi-Agent Prototype (Generator + Critic)

An expansion layered on top of the existing single-Generator workflow above without changing it: a separate **Critic** agent reconciles the Generator's draft against an optional reference (a canonical tab/chord chart) before you review it, with a small **router script** handling the loop-back decisions in between. This section is the design contract the pieces below follow — see `tab-generator-architecture.md` for the original design doc and node-by-node rationale, and `tab_generator_graph_v3.svg` for the current diagram.

### Why a human routes between agents instead of a program

A "real" graph-orchestration runtime would have a script call the Claude API directly for both the Generator and Critic steps. That requires an Anthropic Console API key, which is billed separately (pay-as-you-go) from a Claude Pro/Max subscription — Cowork/chat usage draws on the subscription's included usage, an API key does not. To avoid that ongoing per-tab cost, Generator and Critic stay as two separate Cowork skills that **you** invoke manually in sequence — you're the one deciding when to loop back, not a program. The node design (objectives, inputs/outputs, what triggers a revision) is still a genuine two-agent pipeline with cycles; only the control-flow *execution* is manual rather than automated. The router script (below) still gets you real, hand-written routing/termination logic — it just prints a decision instead of acting on it via an API call.

### The interface between Generator and Critic: `generated_notes.csv`

The two agents don't share a conversation, so a file is the entire interface between them — same role `notes.csv`/`meta.json` play between the local phase and the Generator. Written by the Generator skill's Step 14 (`build_critic_handoff_table()` in `tab_pipeline_v2.py`), one row per assigned note:

| Column | Meaning |
|---|---|
| `start_time_s`, `end_time_s` | Slice timing, synced to the source video |
| `pitch_midi`, `string`, `fret` | The assigned note |
| `velocity` | From the original transcription — the Critic's loudness signal |
| `likely_overtone` | From `flag_octave_overtones()` — the Critic's primary review target |
| `impossible_stretch` | From `flag_impossible_stretches()` — should already be resolved by the Generator's own Step 7 self-check; a `True` here means one slipped through |
| `chord` | The label active at that note, from `label_chords()` — the Critic's harmonic-fit signal |

### Reference input: three modes, one target representation

The Critic (and the Generator, when a reference is supplied at generation time) accepts a reference in any of three forms:

1. A link to a canonical tab (Ultimate Guitar, Songsterr, etc.)
2. A link to a page with just the chord progression
3. The chord progression typed directly in chat (e.g. "Verse: A-D-E-F#m, Chorus: A-E-Am-D")

All three normalize down to the same target representation — **chord progression by section** — rather than trying to align a fetched tab note-by-note against the Generator's timestamped output. A fetched reference tab has its own bar/measure structure with no absolute timestamps, so precise alignment against audio-timestamped data is fragile; matching at the coarser "which section, which chord" level is far more robust and is genuinely the signal the Critic's keep/remove judgment (loudness + chord fit, per `generated_notes.csv`) actually needs. A successfully fetched full tab can still contribute a low-confidence bonus signal when a specific passage is obviously alignable (e.g. a distinctive intro riff), but that's a bonus, not the core mechanism — modes 2 and 3 carry just as much of the signal that matters.

Fetch reliability varies by site and isn't guaranteed: Ultimate Guitar pages are often extractable as text (not always — paywalled "Pro" tabs won't work), Songsterr is canvas-rendered and unlikely to yield usable text from a plain fetch at all. Both skills need a graceful fallback — if a fetch comes back unusable, say so plainly and ask for the chords/section to be pasted instead, rather than guessing at what the reference says.

### Critic output contract

The Critic's output is what the router script reads — structured JSON, not prose:

```json
{
  "song_title": "MySong",
  "reference_mode": "canonical-tab-link | chord-chart-link | typed-progression | none",
  "notes_reviewed": [
    {
      "start_time_s": 12.34,
      "pitch_midi": 76,
      "verdict": "confirmed-extraneous | confirmed-legitimate-difference | ambiguous",
      "rationale": "one line citing loudness/chord-fit/reference"
    }
  ],
  "overall_status": "pass | needs-regeneration",
  "regeneration_notes": ["specific complaints for the Generator — only when overall_status is needs-regeneration"],
  "listen_check_needed": [
    {
      "time_range_s": [176.0, 180.5],
      "pattern": "notes require frets outside the riff's known/stated range, and/or unusually long sustain relative to surrounding material",
      "question": "is another instrument (e.g. an organ) audible here that might be bleeding into the guitar stem?"
    }
  ]
}
```

Only `confirmed-extraneous` notes trigger a loop back to the Generator. `confirmed-legitimate-difference` and `ambiguous` both proceed to human review instead of auto-looping — the reference is corroborating evidence, not ground truth (there'd be no need for the Generator at all if it were), so a discrepancy shouldn't automatically mean the Generator was wrong. `ambiguous` exists specifically for cases the Critic can't confidently resolve either way; those get surfaced to you annotated as uncertain rather than the Critic guessing.

`listen_check_needed` is a different category from `ambiguous`, not a duplicate of it — `ambiguous` means more evidence (chord-fit, reference, velocity) might resolve the question; `listen_check_needed` means no amount of that evidence *can* resolve it, because the information needed lives in the audio's timbre, which doesn't survive Basic Pitch's conversion into discrete note events. A guitar's own harmonic overtone and a real second instrument (organ, keys, a bleeding vocal) can produce an *identical* note-level signature — same octave relationship, comparable loudness — so this is a structural blind spot in the pipeline, not a confidence gap the Critic can close with more reasoning. Concrete triggers worth flagging here: notes requiring a fret position outside a range the user has already told you the passage stays within; a cluster of notes with notably longer sustain than the surrounding material (a decaying plucked string vs. a held tone); or any other pattern where the honest answer is "I can't tell from this data, but you can tell from your ears."

The `guitar-tab-critic` skill (`.claude/skills/guitar-tab-critic/SKILL.md`) implements this contract.

## Known limitations / possible future improvements

- **Position-drift on long, high-fret passages with no open strings.** The hand-position heuristic resets when open strings appear; a long stretch with none can let an early ambiguous note pull the estimate to an implausible position and keep it there. Worth a look whenever a tab has a sustained run above fret ~15. The barre-chord reward (see Key design decisions) can trigger the same mechanism from a *legitimate* barre elsewhere in the song — a correct barre recognition shifts the running position estimate, which can then change how a later, unrelated passage gets fretted. Validated on real recordings as not a problem in practice (differences traced down were either equally valid or genuine improvements), but worth knowing the mechanism if a future tab has an odd-looking passage some distance after a barre chord.
- **Chord labels are a rough approximation by design** — a rolling window, no attempt at precise change-boundary detection. Fine for a progression reference; not a substitute for a real chord chart.
- **The chord-labeling window (`window_s`, default 2.0s) can be too coarse for fast harmonic rhythm.** Confirmed directly against a real song with a dense, fast-moving intro (17 chord changes in ~15-20s, including passing diminished chords): at the default window, zero diminished chords were detected despite `"dim"` being a valid template; shrinking to 0.5s recovered them. But the same change roughly *doubled* the chord-change rate on two other songs that already had clean, accurate reads at the default — meaning a flat global change trades one problem for another. Not fixed; likely needs the window to adapt to each song's actual harmonic rhythm rather than a single constant.
- **The chord label can lag a real chord change by a second or more** when the outgoing and incoming chords share tones — confirmed directly (Gmaj7 stayed labeled for ~1.4s after the notes had already moved to D). A recency-weighted version of `match_chord()`/`label_chords()` (pitch classes decay toward zero weight the longer since they last sounded, instead of counting equally for the full 2s window) was built and tested specifically to fix this, and directly disproven: it relabeled 28% of one song's slices and *increased* overall label-change frequency (more instability, not less), and didn't even fix the originally-diagnosed case. The failure mode is informative for next time — the approach assumed a lingering off-chord pitch was stale residue from the previous chord decaying away, but the real culprit was a note being continuously, freshly re-struck (an open string ringing as a pedal/color tone), which never decays because it keeps refreshing itself. A real fix needs to distinguish "stale leftover" from "legitimately still-ringing color tone," not just decay-by-elapsed-time. Reverted; left as an open problem.
- **Chord labeling has a structural bias against power chords, fixed for that case specifically.** Confirmed on a real power-chord/drone-heavy song: the "5" (power chord, root+5th only) template lost to bigger 3-4 note templates on essentially every slice, because an omnipresent low-string pedal tone was almost always sitting in the scoring window as an unavoidable "extra" note against the 2-note template, while bigger templates could reinterpret that same note as one of their own tones and dodge the penalty. This is a different mechanism from the chord-lag issue above (not about staleness/timing, about template size having more room to absorb noise) and was fixed narrowly — a separate, lower extra-note penalty (`power_chord_extra_penalty`, default 0.75, use ~0.25 for power-chord-heavy genres) applied only when scoring the "5" template — validated with zero regression on the acoustic song that has no power chords (0 of 1427 slices changed), unlike the disproven lag fix above which touched every slice's scoring. Still imperfect: getting the exact intended chord (e.g. G5 specifically, not a tied-and-lost-on-iteration-order neighbor) also needed a shorter `window_s` (0.75s vs. the 2.0s default) for that song's faster harmonic rhythm — the two issues compound, and neither alone fully resolved it.
- **No rhythm/measure notation.** The tempo estimate (see Key design decisions) is a single BPM, not a beat grid. A future pass could go further and quantize onsets into measures using the same `librosa.beat.beat_track` output — a deliberate deferral, not an oversight.
- **Tempo estimate validated against two real songs.** Both High confidence, both within 0.3-0.4 BPM of the actual published tempo (89.3 vs. 89, 92.2 vs. 92). Two data points, not exhaustive — songs with tempo changes, heavy rubato, or a weak rhythm section in the mix haven't been tested yet and would be the next thing to check if a future estimate looks off.
- **Gear recommendations are qualitative reasoning**, not measured. A future version could pull actual audio features (spectral brightness, distortion/clipping signatures) to ground it in something more concrete.
- **Unverified**: whether Cowork's sandbox can write directly to a Dropbox-synced Obsidian vault path on any given machine, or only to the shared project folder.
- **No song history/log.** Each run is independent — deliberately not built yet, easy to add later if it turns out to be useful.
- **Environment fragility.** `tabenv`'s dependencies (`basic-pitch` 0.3.0 especially) needed three compatibility fixes (a `setuptools`/`pkg_resources` version pin, an ONNX-instead-of-TensorFlow model swap, a `scipy.signal.gaussian` shim) — all baked into `tab_pipeline_v2.py` and the pinned requirements file, but worth knowing about if the venv ever needs rebuilding from scratch. The `setuptools<81` pin is also what keeps `resampy` (a librosa dependency) working — it emits the same `pkg_resources`-deprecated warning basic-pitch does, harmless today but both will need a real fix (not just a version pin) once setuptools actually removes `pkg_resources` in some future release. Separately, `basic-pitch` also warns on startup that CoreML/TFLite backends aren't installed — expected and harmless, since the project deliberately uses the ONNX backend (see above), not either of those.
- **Pipeline B is YouTube-only** and depends on caption availability/quality — a video with no captions, or poor auto-captions, will have much weaker section/repeat detection. Not yet handled: a graceful "partial" mode when captions are sparse rather than absent.
- **Dedup take-selection is a judgment call**, not a hard rule — "best take" is informed by similarity scores and note density, but which take is actually clearest/most complete is something the agent decides per section, not something computed with certainty.
