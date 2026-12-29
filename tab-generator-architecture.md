# Tab Generator: Multi-Agent Architecture Expansion

## Context

The current system has two stages:

1. **Python audio pipeline** (existing, unchanged) — extracts audio, isolates the guitar stem, infers key, runs Basic Pitch, outputs a CSV of note/frequency data.
2. **Single AI step** — takes the CSV, applies hand-position rules, generates chords, and writes tab to markdown.

Known failure modes in the current system:

- Noisy output — faint notes (likely overtones) clutter the tab.
- Chord inference is sometimes wrong, particularly slash chords.
- Hand position choices are sometimes suboptimal for how the part is actually best played.

## Goals of this expansion

- Ground chord/tab generation against a reference (canonical tab or widely-accepted chord chart) when one exists.
- Add an evaluation step that catches hand-position and chord-correctness problems before the tab reaches the user.
- Add a human-in-the-loop step so the user can give feedback and get a revised tab, iteratively.
- Do all of this without touching the existing Python pipeline, and while keeping token consumption low.

## Pattern: graph orchestration with a nested evaluator-optimizer loop

This is not a straight pipeline, because generation needs to be able to loop back on itself based on feedback — from an automated check, and separately from the human. A graph (nodes + explicit edges, including cycles with a termination condition) is the right formalism, as opposed to a one-way sequential or hierarchical pattern.

Within the graph, the generation → evaluation → regeneration cycle is itself an instance of the **evaluator-optimizer** pattern, run twice: once cheaply with a heuristic (no LLM call), and once with an LLM-based critic for judgment calls the heuristic can't make.

## Nodes

### 1. Audio pipeline (unchanged)
Existing Python code. Stem isolation, key inference, Basic Pitch → CSV. No changes.

### 2. Tab generation agent
Takes the CSV and a reference tab or chord progression as direct input, and produces chords, tab, and hand position choices in a first pass. Reference lookup is **not** a separate retrieval node — no search step needed; the reference is handed to the agent alongside the CSV as it writes. This keeps the graph simpler and avoids an extra node for something that's really an input, not a job of its own.

On revision passes (from any loop below), this node also receives:
- The prior tab output
- The specific complaints from whichever evaluator triggered the revision

### 3. Heuristic evaluator (code, not an LLM call)
Runs first, cheaply, as a pre-filter before the more expensive critic agent. Scoped narrowly to **physically impossible stretches only** — a fret-hand jump between consecutive notes/chords that exceeds a defined threshold no human hand can make. This is *not* where hand-position quality tradeoffs get judged (see human review below) — it's just a sanity check for outputs that couldn't be played at all.

- **Pass** → proceed to critic agent.
- **Fail** → loop back to tab generation agent with the specific complaint (e.g., "measure 12: jump from fret 2 to fret 9 exceeds playable stretch").

*(Open question: worth confirming whether this step is still wanted now that hand-position judgment lives with human review — flagged in Open Parameters below.)*

### 4. Critic agent (adversarial to the generator, scoped to outliers — not a debate)
An LLM agent with a distinct objective from the generator, focused on one primary check:

- **Notes not present in the reference tab or chord progression** — this is the priority check, and the main lever for cleaning up noise from faint/overtone artifacts that survive the audio pipeline, as well as catching notes the generator misidentified against what the reference actually shows.

This is deliberately **not** where hand-position tradeoffs are evaluated — that's handled by the human, since it involves subjective judgment (comfort, tone, playing style) that a critic agent has no good grounds to arbitrate. Keeping the critic's job narrow to "is this note actually there" makes it a well-defined, verifiable check rather than an open-ended review, which is why a single critique-and-revise pass is enough — no need for multi-round debate.

- **Pass** → proceed to human review.
- **Fail** → loop back to tab generation agent with the specific outlier notes flagged.

### 5. Human review
Presents the current tab to the user, who reviews two things:

- **Hand position tradeoffs relative to the reference** — where the generator's chosen position differs from the reference and why, since this is a judgment call only the user is positioned to make (comfort, tone goals, what they intend to actually practice).
- **General feedback** — anything else (e.g., "that's a slash chord, not what you inferred," "play that passage at the 7th fret instead").

Feedback gets appended as additional context for another generation pass — same mechanism as the automated loops, human as the evaluator instead of code or a critic agent.

- **Accept** → finalize.
- **Revise** → loop back to tab generation agent with the user's feedback.

### 6. Finalized tab
Output written to markdown, as today.

## Loop termination

Both the heuristic loop and the critic-agent loop, and the human review loop, need a hard cap (e.g., 3–4 iterations) with a fallback state: if the cap is hit, output the best attempt so far with any remaining known issues flagged inline, rather than looping indefinitely.

## Why not full debate, blackboard, or a separate retrieval agent

- **Full debate** (symmetric agents arguing over multiple rounds) is overkill here — the failure modes are checkable against explicit criteria, not genuinely ambiguous questions needing multiple perspectives.
- **Blackboard architecture** (shared memory, implicit coordination) trades away traceability for flexibility this system doesn't need — a small number of well-defined nodes with explicit edges is easier to debug and cheaper to reason about.
- **Separate reference-lookup node** was considered but folded into the generation agent's own step per your direction — one fewer node, one fewer hop, and the reference is only useful in the context of generation anyway.

## Open parameters to tune during implementation

- Movement-distance threshold for the heuristic evaluator's impossible-stretch flag.
- Whether to keep the heuristic evaluator at all now that hand-position *quality* judgment lives entirely with human review — it may still be worth keeping as a cheap catch for genuinely impossible stretches, but confirm this isn't redundant before implementing.
- Iteration caps for each loop (may differ — human loop probably wants a higher cap than the automated ones, since it's the user's own time being spent).
- How strictly the critic agent should flag outliers — e.g., whether it should tolerate small reference discrepancies (an alternate but valid voicing) or flag every deviation and let the user decide.
