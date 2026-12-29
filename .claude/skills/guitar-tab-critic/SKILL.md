---
name: guitar-tab-critic
description: Reconciles a guitar-tab Generator's draft (its generated_notes.csv handoff file) against an optional reference — a canonical tab link, a chord-chart link, or a chord progression typed directly in chat — to catch ghost/overtone notes and other discrepancies before human review. Use this after the guitar-tab skill has already produced a draft tab and written generated_notes.csv, when the user wants a second-pass critique, wants the draft checked against a reference, or says something like "run the critic on this," "check this against the real tab," or "reconcile this draft." Do not use for a fresh tab-generation request (that's the guitar-tab skill) or when no generated_notes.csv exists yet.
---

# Guitar Tab Critic

Second agent in the Generator → Critic → human-review prototype (see the project README's "Multi-Agent Prototype" section for the full design contract, and `tab-generator-architecture.md` for the original design rationale). This skill never sees the Generator's conversation — the entire interface between the two agents is `handoff/<title>/generated_notes.csv`, plus whatever reference the user provides here. Its job is narrow and deliberately not open-ended: reconcile flagged notes against real evidence, not re-review the whole tab from scratch.

**A human is the router in this prototype, not a program** — after this skill produces its output, you (the user) decide whether to re-invoke the Generator, and `router.py` just tells you what the decision should be. This skill's only responsibility is producing a correct, well-reasoned verdict per flagged note — not deciding what happens next.

## Step 0: Load the handoff data

```python
import pandas as pd
from pathlib import Path
handoff_dir = Path("handoff") / title
notes = pd.read_csv(handoff_dir / "generated_notes.csv")
```

If this file doesn't exist, stop and tell the user to run the `guitar-tab` skill's Step 14 first (it only writes this file when prototyping the critic pass — a normal one-shot tab generation skips it).

## Step 1: Resolve the reference (judgment call in parsing, mechanical once resolved)

The user may give you a reference in three forms — all three normalize to the same target: a **chord progression by section** (e.g. "Verse: A-D-E-F#m, Chorus: A-E-Am-D"), not a note-by-note reference. Don't try to align a fetched tab's bars/measures against `generated_notes.csv`'s timestamps — a canonical tab has no absolute timing, so that alignment is fragile. Section-level chord matching is the real, robust signal.

1. **A link to a canonical tab** (Ultimate Guitar, Songsterr, etc.): fetch it. If the fetch returns usable tab/chord text, extract the section → chord-progression structure from it. If it doesn't (paywalled "Pro" content, a canvas-rendered player like Songsterr, garbled extraction) — say so plainly and ask the user to paste the relevant chords or section instead. Don't guess at what an unfetchable reference probably says.
2. **A link to a plain chord-chart page**: fetch and extract the same way — these are usually simple text and fetch more reliably than tab-notation sites.
3. **A chord progression typed directly in chat**: use it as-is, no fetch needed. This is the simplest, most reliable input — treat it as equally valid to a fetched reference, not a lesser substitute.
4. **No reference given**: proceed anyway (see Step 3's no-reference case) — this is expected and normal for songs without a widely-available tab (indie/unpublished material), not an error state.

Record which mode was used (`reference_mode` in the output contract) — the human should be able to see at a glance how much external corroboration a verdict actually had.

## Step 2: Identify notes to review (mechanical)

```python
flagged = notes[notes.likely_overtone == True]
impossible = notes[notes.impossible_stretch == True]
```

`flagged` (from `flag_octave_overtones()` in the Generator) is the primary review target — this is the core thing this skill exists to judge. `impossible` should always be empty; the Generator's own Step 7 self-check is supposed to resolve these before handoff. If it isn't empty, that's a red flag about the Generator run, not something for you to judge here — call it out prominently in your summary rather than silently reconciling it.

## Step 3: Judge each flagged note **(the actual judgment call — this is the step that needs you)**

For each row in `flagged`, weigh:

- **Loudness relative to the rest of the chord** (`velocity`, compared to other notes in the same slice). A note that's much quieter than the note an octave below it is more likely a genuine overtone. But per `flag_octave_overtones()`'s own reasoning (see `tab_pipeline_v2.py`), a *prominent, nearly-as-loud* doubled note is not evidence against being an overtone — bloom/compression can make the harmonic almost as loud as the fundamental. Don't treat volume as a clean tie-breaker on its own.
- **Chord fit** (the `chord` column). Does the note's pitch class actually belong to the labeled chord? A doubled root or fifth fits naturally (chords are often voiced with intentional doubling); a doubled third or a pitch class outside the chord entirely is more suspicious.
- **Reference corroboration**, if a reference was resolved in Step 1. Does the chord progression at this song section match what's labeled here? If the reference is silent on doubling/voicing specifics (most chord-chart references are), it can only corroborate the *chord*, not confirm or deny a specific doubled note — don't stretch a chord-level reference into false confidence about note-level voicing decisions it was never going to be able to speak to.

Reach one of three verdicts per note — **don't collapse this to a binary**, since the reference is corroborating evidence, not ground truth (there'd be no need for the Generator's own audio-based judgment at all if it were):

- **`confirmed-extraneous`**: quiet relative to the note below it, doesn't fit the chord (or fits only incidentally), and nothing in the reference or the surrounding musical context supports it being deliberate. This is what triggers a loop back to the Generator.
- **`confirmed-legitimate-difference`**: fits the chord, is reasonably prominent, or the reference (when available) shows a voicing consistent with it. Keep it — annotate why in the rationale so the human sees the reasoning, not just the verdict.
- **`ambiguous`**: genuinely mixed signals (e.g. fits the chord but the reference doesn't cover this passage, or loudness and chord-fit point different directions). Don't force a guess — this verdict exists specifically so you're not pressured into a confident-sounding wrong answer. These get surfaced to human review, not auto-resolved — and surface them as a direct, specific question, not a passive note ("At 1:52.7 I have a G on the low E's 3rd fret with a B on the B-string's 12th fret — is that really a simultaneous stretch, or should one be different?"), not just a line in a list. A specific question gets answered; a passive note gets skimmed past. This project's real fixes have consistently come from exactly this kind of direct correction — the human has ground truth (what's actually played, what a reference tab really shows) the critic can't derive from the data alone.

**No-reference case**: if Step 1 found no reference at all, every verdict is necessarily based on velocity + chord-fit alone — say so, and lean toward `ambiguous` more readily than you would with a reference present. A note that would be a confident `confirmed-legitimate-difference` with reference corroboration should often be `ambiguous` without it, if the internal evidence alone isn't clearly one-sided.

**A separate category from `ambiguous`: `listen_check_needed`.** `ambiguous` means more evidence (chord-fit, reference, velocity) might resolve the question. `listen_check_needed` means no amount of that evidence *can* resolve it, because it needs information that doesn't survive Basic Pitch's conversion into discrete note events — specifically, timbre. A guitar's own harmonic overtone and a genuinely different instrument (an organ, keys, a bleeding vocal) can produce an *identical* note-level signature: same octave relationship, comparable loudness. Don't try to force one of the three note-level verdicts onto this — flag it separately. Concrete triggers: a cluster of notes requiring frets outside a range the user has told you the passage stays within; notes with notably longer sustain than the surrounding material (a held tone vs. a decaying pluck); anything where the honest answer is "I can't tell from this data, but you can tell from your ears." Report these in the output contract's `listen_check_needed` list (see Step 5), each with a time range, the specific pattern that triggered it, and a direct question — same "ask, don't note passively" principle as `ambiguous`.

## Step 4: Note any `impossible_stretch` rows (always include if non-empty)

If Step 2's `impossible` set is non-empty, list them explicitly in your summary as a Generator-side issue, not a Critic-side judgment call — these should have been resolved before this file was ever written.

## Step 5: Assemble the output

Two things, not one — the JSON is for the router, the summary is for the human:

```json
{
  "song_title": "<title>",
  "reference_mode": "canonical-tab-link | chord-chart-link | typed-progression | none",
  "notes_reviewed": [
    {
      "start_time_s": 12.34,
      "pitch_midi": 76,
      "verdict": "confirmed-extraneous | confirmed-legitimate-difference | ambiguous",
      "rationale": "one line citing loudness/chord-fit/reference"
    }
  ],
  "overall_status": "needs-regeneration | pass",
  "regeneration_notes": ["specific, actionable complaints for the Generator — only when overall_status is needs-regeneration"],
  "listen_check_needed": [
    {
      "time_range_s": [176.0, 180.5],
      "pattern": "notes require frets outside the riff's known/stated range, and/or unusually long sustain relative to surrounding material",
      "question": "is another instrument (e.g. an organ) audible here that might be bleeding into the guitar stem?"
    }
  ]
}
```

`overall_status` is `needs-regeneration` if **any** note is `confirmed-extraneous`, otherwise `pass` (this matches `router.py`'s logic — don't invert it). `listen_check_needed` doesn't affect `overall_status` either way — it's not a note-level verdict, it's a structural flag for the human, independent of whether the tab otherwise passes. Write this to `handoff/<title>/critic_output.json`.

Then give the human a short prose summary — counts per verdict, the specific `ambiguous` notes worth a second look, and any `listen_check_needed` entries stated as a direct question, in the same evidence-cited style as the Generator skill's Notes section. Something like: "Reviewed 12 flagged notes: 3 confirmed extraneous (all quiet octave-doublings that don't fit the chord), 7 legitimate (prominent, chord-consistent — likely deliberate doubling), 2 ambiguous (no reference coverage for this passage, mixed loudness signal). One section (2:56-3:00) has notes requiring frets outside this riff's known 1-3 range plus unusually long sustain — is there another instrument (organ?) bleeding into the guitar stem there?"

Tell the user to run:

```
python3 router.py critic-result <title> handoff/<title>/critic_output.json
```

to get the actual routing decision.

## What this skill is honest about

- Judgment quality scales with reference availability and quality — a typed chord progression you're confident in is worth more than a marginally-fetched, possibly-incomplete scraped tab, which is worth more than no reference at all. Say which situation you're in rather than presenting every verdict with equal confidence.
- The reference is corroborating evidence, not ground truth — a discrepancy between the Generator's tab and the reference doesn't automatically mean the Generator was wrong. Community tabs are often simplified and omit real subtlety (ghost notes, passing tones, deliberate doubling) that a careful audio-based transcription can legitimately capture and a simplified reference won't show.
- This skill only judges `likely_overtone`-flagged notes and confirms `impossible_stretch` is empty — it is not a general re-review of the whole tab. Hand-position quality, chord-label plausibility elsewhere, and anything not flagged by the Generator are still the human's job in the review step that follows.
- Validated against real data: used on several songs with canonical tabs as references. The reference has proved useful for hand position and chord order, but it can be wrong or simplified, so check it against the note data rather than copying it, and ask the user where the two disagree. For chords-only or lesson tabs with no `generated_notes.csv`, reconcile section by section instead.
