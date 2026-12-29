---
name: guitar-tab
description: Generates a guitar tab (Obsidian-ready Markdown) from a YouTube video or a local audio file (mp3/wav), using Demucs source separation, Basic Pitch transcription, and idiomatic fret-position reasoning — every tab also includes a guitar/amp gear recommendation from the user's own collection (in gear.md) by default, not just when asked. Use this whenever the user wants a tab made from a YouTube link, a video, an mp3, or any audio recording of a guitar part; wants to transcribe a riff, lick, solo, or "what he's playing" from a video/audio link into tab notation; mentions a timestamp into a YouTube video (e.g. "starting around 2:30") for a specific section to tab out; wants a song transposed to a different key or asks about capo position; or asks which guitar/amp to use for a song. Trigger even if they don't say "tab" explicitly.
---

# Guitar Tab Generator

Turns a YouTube video or a local audio file into a guitar tab, written as Markdown into the user's Obsidian vault. This is a real audio-analysis + music-theory reasoning workflow — several steps need you to actually look at the data and make a judgment call, not just call a function. Those are marked **(judgment call)**.

## Two phases — read this before doing anything

This skill's work splits across two separate environments, and mixing them up is the most likely way to get stuck:

- **Local phase** (heavy ML — Demucs/torch, Basic Pitch/tensorflow+onnx, `yt-dlp`, `librosa`): must run on the user's own Mac, in the `tabenv` venv. This step **cannot** run inside a cloud sandbox (Cowork's sandbox is a different OS/CPU architecture entirely — a macOS-compiled Python/torch install just won't execute there — and YouTube downloads from cloud-provider IPs are unreliable anyway). It's also the expensive, verbose part (multi-minute compute, noisy progress-bar output), so keeping it out of this session's context is a real efficiency win, not just a compatibility workaround.
- **This phase** (reasoning — everything below): pure `pandas`/`numpy`, no compiled ML dependencies, runs anywhere including a Cowork sandbox. Starts from the small handoff bundle the local phase produces, not from raw audio.

**If you're running in a sandboxed/cloud environment and can't reach `~/venvs/tabenv`**: don't try to install Demucs/Basic Pitch/torch/tensorflow here. Instead, check for `handoff/<title>/` in the project folder (see Step 0). If it's missing, tell the user to run the local phase themselves first, with this exact command:

```
~/venvs/tabenv/bin/python3 tab_pipeline_v2.py "<youtube-url-or-local-file>" <title>
```

(add `--start-seconds N` to override a YouTube `?t=` param or trim a local file). They can run this in a plain terminal — no Claude session needed, it's a stable script at this point. It writes `handoff/<title>/notes.csv` and `handoff/<title>/meta.json` into this same project folder, which is what you pick up from below.

If you're running locally on the Mac with `tabenv` available, you can do both phases yourself — but the local phase is still best run outside heavy back-and-forth reasoning, since its output is verbose and mostly irrelevant to the actual tab-drafting work.

## Step 0: Check for the handoff bundle

```python
from pathlib import Path
handoff_dir = Path("handoff") / title
notes_csv = handoff_dir / "notes.csv"
meta = handoff_dir / "meta.json"
```

If both exist, read `meta.json` for `source`, `duration_s`, `key_estimate` (`{key, correlation}`), and `tempo_estimate` (`{bpm, confidence}`), and proceed to Step 1. If not, stop and tell the user to run the local-phase command above.

## Step 1: Load notes (mechanical)

```python
from tab_pipeline_v2 import load_notes
df = load_notes(notes_csv)
```

## Step 2: Infer tuning **(judgment call)**

Default to `STANDARD_TUNING`. But look at the raw pitch distribution first — `df.pitch_midi.value_counts().sort_index()`. If there's a recurring low note *below* standard's lowest string (MIDI 40) that shows up often (dozens of times, not a one-off), that's a real tuning signal, not noise — a low pedal tone under a melody is a classic Drop D (or other alternate-tuning) fingerprint. This happened on a real test clip and was correct. State your inferred tuning with a confidence level (High/Medium/Low) in the final output rather than silently assuming standard.

## Step 3: Use the key estimate **(judgment call in how you apply it)**

`meta.json`'s `key_estimate` (from `estimate_key`, run during the local phase) is a **soft signal**, not a note filter. A piece with a real chromatic walking bass line or blues-inflected passing tones will legitimately score outside the estimated key — don't reject notes for being "outside the key." Use it to corroborate chord-naming decisions (e.g. is this ambiguous no-3rd voicing better read as major or minor?) and cite the correlation value as your confidence signal.

`meta.json`'s `tempo_estimate` (from `estimate_tempo`, run during the local phase on the full pre-separation mix — drums/rhythm give a stronger beat signal than an isolated guitar stem) is a single summary BPM for practice/metronome reference, not a beat-grid — this pipeline still doesn't do rhythm quantization. Report it plainly with its confidence label; a Low confidence means the detected beat spacing was inconsistent (likely rubato/expressive timing, or a tempo change mid-song) and the number is a rough center-of-mass, not a number to trust blindly against a metronome.

## Step 4: Filter noise (mechanical, pass the inferred tuning)

```python
from tab_pipeline_v2 import filter_notes
df = filter_notes(df, tuning=inferred_tuning)
```

Combines statistical rarity filtering (drops one-off outlier pitches) with a physical-playability check (drops anything below the tuning's lowest open string or absurdly above the highest fret) — the latter is a harder signal since it's about what's physically possible on the instrument, not probability.

## Step 5: Flag likely harmonic overtones (mechanical, judgment in how you use it)

```python
from tab_pipeline_v2 import flag_octave_overtones
df = flag_octave_overtones(df)  # adds a 'likely_overtone' column
```

Flags notes that sit exactly 1 or 2 octaves above a comparably-loud lower note — the 2nd/4th harmonic of any note lands precisely on the octave, so this is the signature of harmonic-rich amp compression ("bloom") or acoustic sympathetic resonance, not necessarily an independently played note. Confirmed against a real recording (three simultaneous octaves of the same note, matching exactly this pattern) and cross-checked with velocity: the higher note doesn't have to be quieter to be an overtone (a prominent, nearly-as-loud 2nd harmonic is itself a hallmark of bloom, not evidence against it) — that's why the threshold is lenient rather than requiring a clear volume drop.

The onset window is deliberately asymmetric, not just a fixed tolerance: a candidate can trail its fundamental by up to 0.35s (`trailing_tolerance`) but only lead it by up to 0.1s (`onset_tolerance`). This was a real miss, not a hypothetical: on an acoustic recording, a struck open D chord's octave-up ring (D4) started ~0.28s after the fundamental (D3) as the pick transient decayed and the harmonic content became relatively more prominent — well past the original tight, symmetric 0.1s window. Real acoustic/harmonic resonance often becomes audible *after* the initial attack, not necessarily within the same instant, which is why trailing gets much more room than leading.

This is a **candidate flag, not an automatic filter** — deliberate octave-doubled voicings are a real (if less common) guitar technique, so don't silently drop flagged notes. During the review pass (Step 8), decide per-flag whether a note reads as genuine overtone noise worth excluding or dropping a mention in Notes, vs. real content — trust the flag more when there's independent reason to expect harmonic-rich amp content on the source recording (e.g. the user telling you about the amp's compression/sag characteristics).

A separate, narrower check catches a different category of noise — one that doesn't require an octave relationship at all:

```python
from tab_pipeline_v2 import label_chords, drop_isolated_off_chord_notes
chords_pre = label_chords(fretted)  # a rough pre-pass estimate, before final fretting
drop_isolated_off_chord_notes(fretted, chords_pre, df)
```

Drops an isolated single note when it fits neither the established chord nor typical nearby loudness — validated on real data to catch stray noise a chord-fit-only or octave-only check would miss. **Deliberately scoped to isolated single-note slices only** — a broader version (checking every note in every chord) was tried and directly disproven: it flagged the legitimate first note of a genuine new chord (since a chord's first note never "fits" the chord before it, by definition) and a legitimate note misjudged only because the chord *label* itself was imprecise (major vs. minor ambiguity). Don't re-generalize this past isolated notes without re-solving both of those failure modes first.

## Step 6: Assign frets (mechanical)

```python
from tab_pipeline_v2 import fret_notes
fretted = fret_notes(df, tuning=inferred_tuning)
```

Deterministic idiomatic string/fret assignment — minimizes distance from a running hand-position estimate, treats open strings as free. Each slice has `start`, `end`, `assignment` (list of `(string, fret, pitch)`), and `unplayable` (pitches that didn't fit any string — usually stem-separation bleed).

## Step 7: Self-check for impossible stretches (mechanical gate + judgment on fix)

```python
from tab_pipeline_v2 import flag_impossible_stretches
flag_impossible_stretches(fretted)  # adds sl['impossible_stretch'] = True in place
```

This is a hard-physical-constraint gate, not a hand-position quality judgment (that's Step 9's job) — it flags chords whose simultaneously-fretted notes span more distance than a human hand can stretch at once, using actual physical fret spacing rather than raw fret count. A jump *between* separate chords is never flagged here (the hand is free to move in a gap between two non-overlapping chords — that's a comfort/tempo question for Step 9, not a hard impossibility).

If anything is flagged, try the automatic self-correction first:

```python
from tab_pipeline_v2 import resolve_impossible_stretches
resolve_impossible_stretches(fretted, tuning=inferred_tuning)  # tries an alternate string, in place
```

This resolves real cases (validated against a test song: cleanly fixed 35 of 109 flagged chords by moving a note to an available alternate string) — `fret_notes()`'s search only tracks distance from a running hand-position estimate per note, so it can pick a per-note-cheap assignment that's collectively unplayable as a chord; this retries with an explicit whole-chord stretch check.

For whatever remains flagged, try a second pass:

```python
from tab_pipeline_v2 import drop_overtone_notes_causing_impossible_stretch
drop_overtone_notes_causing_impossible_stretch(fretted, df)  # drops a likely_overtone note if that resolves the span
```

Also validated on real data: a `likely_overtone`-flagged note can pass the critic's usual chord-fit/loudness check and still be physically impossible to fret alongside the rest of its chord — playability overrides "looks legitimate" here, not the other way around. This resolved a further 33 of the remaining 74 on that song (39 of them had a high-fret note sitting exactly 1-2 octaves above another note in the same chord, the same signature `flag_octave_overtones()` looks for). It only ever removes notes already flagged as likely overtones — never invents a reason to drop something that wasn't already under suspicion.

A third pass is available for whatever survives both of the above:

```python
from tab_pipeline_v2 import drop_positional_outlier_from_impossible_stretch
drop_positional_outlier_from_impossible_stretch(fretted)
```

Uses the surrounding passage's actual hand position (median fret from nearby non-flagged slices) as a tiebreaker for which note in a still-flagged chord is the likely outlier, when neither of the above resolves it. **Caution validated by a real failure**: this pass trusts *our own generated output* as its baseline — if a whole region is affected by the position-drift bug (see `fret_notes()`'s `position_smoothing`), the local baseline can itself be wrong, and this pass will confidently pick the wrong note to drop. Confirmed directly: on one case it worked correctly; on an adjacent, same-shaped case seconds later it picked the *opposite* note, because the surrounding slices it was learning from were themselves drifted high. Don't trust this pass's output blindly — if the position-drift fix (`position_smoothing`) hasn't already run cleanly, this pass is building on a possibly-contaminated foundation.

**Do not assume whatever is left after all three passes is a bug.** A note that survives all three is genuinely unexplained, not automatically an error — say so plainly, and don't force either a confident "this is wrong" or a confident "this is fine." A `thumb-over-the-neck` bass-note explanation was tried and directly disproven for large stretches (a thumb anchored at a low fret cannot free a finger to reach a fret 9+ frets away — that's a full position change, not a stretch) — don't reach for it as a default explanation.

**When a chord survives all three passes, ask the user directly rather than just noting it passively.** A passive line in the Notes section is easy to skim past; a specific question isn't. Frame it concretely — the exact frets/strings involved, the timestamp, and what would resolve it (e.g., "At 1:52.7 I have a G on the low E's 3rd fret simultaneous with a B on the B-string's 12th fret — is that really played as a stretch, or should one of these be different? What fret range does this passage actually use?"). This project's real progress has repeatedly come from exactly this kind of direct correction (an AM-radio recording effect, a disproven thumb-technique guess, a reference-tab fret range) — the human has ground truth the algorithm can't derive on its own, so ask for it plainly instead of guessing further or leaving it buried in a note.

## Step 8: Flag harmonics (mechanical)

```python
from tab_pipeline_v2 import flag_harmonics
flag_harmonics(fretted)  # marks likely natural harmonics in place
```

Note this catches a different thing than Step 5's overtone flag: this is about a note landing on a common natural-harmonic *fret* (5/7/12/19) as a deliberate playing technique; Step 5 is about amp-generated overtone content riding along with a fretted note. Both can be true of the same passage — a real natural harmonic and amp bloom aren't mutually exclusive.

## Step 9: Review pass **(judgment call — this is the step that actually needs you)**

Steps 1-8 produce a solid *draft*, not a finished transcription. Look over the fretted slices for things a deterministic heuristic can't judge well:

- **Chords with unusually many simultaneous notes** — even if `fret_notes` found a technically valid assignment, a 5-6 note "chord" is often stem-separation bleed, not real playing.
- **Sustained runs at very high frets (15+)** — could be a genuine high-position lead passage (check whether the underlying pitch data has no lower-fret alternative — if not, it's real), or an early ambiguous note that pulled the position-tracker up with no open strings around to reset it. Flag genuinely uncertain stretches for the user to check against the source rather than presenting everything with equal confidence.
- **Wide, ambiguous intervals** — if genuinely unclear whether it's signal or noise, it's fine to omit a specific fret assignment and say so in the Notes section rather than force a guess.
- **`likely_overtone`-flagged notes (Step 5)** — decide whether each one reads as real amp/harmonic content worth a mention, or noise worth quietly excluding from the tab.
- **`impossible_stretch`-flagged chords (Step 7)** — confirm you already resolved these before getting here; if one slipped through, fix it now rather than rendering an unplayable chord.

This should be lighter than transcribing from scratch — you're spot-checking a draft that's already close.

## Step 10: Label the chord progression (mechanical, always include)

```python
from tab_pipeline_v2 import label_chords
chords = label_chords(fretted)  # one rough chord label per slice
```

This is a rough progression reference, not a beat-accurate chord chart — it matches a rolling window of recently-sounding pitch classes against common chord templates (major/minor/7th/sus2/sus4/add9/power-chord/etc.). It deliberately doesn't try to pin down exact chord-change boundaries, since fingerpicked/arpeggiated chords legitimately share notes across a change. Cross-check it loosely against the key estimate (Step 3), but don't force every label to fit the key — passing chords and color tones are normal.

**Power-chord/drone-heavy songs** (metal, hard rock — anything with a constant low-string pedal tone) need `power_chord_extra_penalty` lowered from the default 0.75, e.g. `label_chords(fretted, power_chord_extra_penalty=0.25)`. Confirmed as a real structural bias, not a guess: a 2-note "5" (power chord) template has the least room of any template to absorb an ever-present pedal tone as an "extra" note, so bigger templates (which can reinterpret that same lingering note as one of their own tones) systematically win the label even when the simpler power chord is what's actually being played. Validated with zero regression on an acoustic, non-power-chord song (0 of 1427 slices changed) — safe to lower for this genre specifically, not something to change as a new global default.

**Also consider a shorter `window_s`** for songs with fast harmonic rhythm relative to the baseline test song (2.0s default) — e.g. `window_s=0.75` for a driving power-chord riff that changes almost every beat. This is the same known per-song tuning need already documented (see Known Limitations), just confirmed to matter for power-chord material specifically, not only fast fingerpicked passages. A shorter window roughly doubles the total chord-label-change count — expected and likely more accurate for genuinely fast harmonic rhythm, not itself evidence of a problem.

## Step 11: Render (mechanical)

```python
from tab_pipeline_v2 import render_tab_ascii
tab_text = render_tab_ascii(fretted, string_labels, chunk=12, chord_labels=chords)
```

`string_labels` should match the inferred tuning (e.g. `{1:'e',2:'B',3:'G',4:'D',5:'A',6:'D'}` for Drop D). Each 12-column block gets a `[m:ss.s]` timestamp automatically, for syncing back to the source video, plus a `Chord: X` label whenever the chord differs from the last one shown (not repeated every block).

## Step 12: Transposition (only if requested)

- **Shifting up**: recommend a **capo** instead of re-fretting — `suggest_transposition_strategy(semitones)` returns the capo fret directly. Simpler and safer (no risk of pushing notes out of range).
- **Shifting down**: actually requires recomputing. Call `transpose_notes(df, semitones)` *before* `fret_notes()`, then re-check for notes below the tuning's floor — flag those as unplayable without an alternate tuning.
- If the user names a target key rather than a semitone count, `key_semitone_shift(source_key, target_key)` computes the delta — but this depends on the key estimate being correct. If the user already knows the song's actual key, use that instead.

## Step 13: Gear recommendation (always include)

Read `gear.md` in this project directory for the user's amp/guitar collection, including specific modifications. Reason about which pairing (down to pickup selection, switch position, or control settings where relevant) best matches the song's tone — qualitative judgment, flag it with a confidence level. Cross-check the inferred tuning against the chosen guitar — none of the guitars in `gear.md` are kept in an alternate tuning by default, so flag if retuning is needed.

This runs every time, not just when explicitly asked — the user cares enough about gear matching that they maintain a detailed `gear.md` specifically for this.

## Step 14: Assemble and write the output

Also write the critic-handoff table — needed only if you're prototyping the separate critic-agent pass (see the project README's Multi-Agent Prototype section); skip it for a normal one-shot tab:

```python
from tab_pipeline_v2 import build_critic_handoff_table
table = build_critic_handoff_table(fretted, df, chords)
table.to_csv(handoff_dir / "generated_notes.csv", index=False)
```

This is the entire interface to a separate critic-agent pass — the critic never sees this conversation, only this file (mirrors how `notes.csv`/`meta.json` are the entire interface between the local phase and this one).

```markdown
# [Song title / source]

Tuning: [inferred tuning] ([confidence level] — [why])
Key estimate: [key] (correlation [X.XX])
Tempo estimate: [X] BPM ([confidence])

## [m:ss]–[m:ss]  Chord: [X]
[rendered tab block(s) — chord labels are already embedded per-block by render_tab_ascii]

Notes:
- [flagged harmonics, likely-overtone notes worth mentioning, uncertain passages, dropped-noise summary, tuning rationale, any chord labels that look off against the key estimate]

Gear recommendation: [pairing + rationale + confidence level]
```

Try writing to the Obsidian vault path: `~/Dropbox/Obsidian/Tab Notes/2. Areas/Music/Songs/<filename>.md`. **If running in a sandbox that can't reach that path** (unverified whether Cowork's sandbox has it), write the file into this project folder instead and tell the user explicitly where it is so they can move/sync it into the real vault themselves.

## What this skill is honest about

- Tuning inference, chord labeling, harmonic detection, and gear recommendations are all reasoned judgment calls — say so, with a confidence level.
- The deterministic fret-assignment pass is good but not infallible, especially on long passages with sustained high-fret runs and no open strings to anchor against. Say when you're not sure a passage matches what's really being played.
- `tempo_estimate` gives a single overall BPM for practice reference, not a beat-grid — there's still no rhythm-quantization step (deliberately deferred). The tab preserves note *order* and rough proportional spacing via chunking, not exact rhythm notation. Songs with tempo changes or heavy rubato will show Low confidence and the number should be treated as a rough center, not exact.
