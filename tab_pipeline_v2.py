import argparse
import csv
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Open-string MIDI pitches, keyed by string number (1 = high e ... 6 = low string).
STANDARD_TUNING = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
DROP_D_TUNING = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 38}
# Krumhansl-Kessler key profiles: relative weight of each scale degree in a
# major/minor key, used to correlate against the audio's actual pitch-class content.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# Chord templates as semitone intervals above the root, for matching a set of
# currently-sounding pitch classes to a chord name — a rough progression
# reference, not a beat-accurate chord chart.
CHORD_TEMPLATES = {
    "": [0, 4, 7], "m": [0, 3, 7],
    "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
    "sus2": [0, 2, 7], "sus4": [0, 5, 7], "add9": [0, 2, 4, 7],
    "dim": [0, 3, 6], "5": [0, 7], "aug": [0, 4, 8],
}


def estimate_key(wav_path: Path) -> tuple[str, float]:
    """Estimate the musical key from audio via chroma correlation (Krumhansl-Schmuckler).

    This is a soft signal, not a note filter: legitimate chromatic passing tones
    (e.g. a walking bass line) will score outside the estimated key, so this should
    inform chord-labeling confidence and note plausibility judgment calls, not be
    used to auto-reject notes.
    """
    import librosa

    y, sr = librosa.load(str(wav_path), sr=None, mono=True)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    profile = chroma.mean(axis=1)
    profile = profile / profile.sum()

    best_key, best_corr = None, -2.0
    for i in range(12):
        major_corr = np.corrcoef(profile, np.roll(MAJOR_PROFILE, i))[0, 1]
        minor_corr = np.corrcoef(profile, np.roll(MINOR_PROFILE, i))[0, 1]
        if major_corr > best_corr:
            best_corr, best_key = major_corr, f"{NOTE_NAMES[i]} major"
        if minor_corr > best_corr:
            best_corr, best_key = minor_corr, f"{NOTE_NAMES[i]} minor"
    return best_key, best_corr


def estimate_tempo(wav_path: Path) -> tuple[float, str]:
    """Estimate the song's overall tempo (BPM) via librosa's beat tracker, for
    practice reference (e.g. setting a metronome) — a single summary number,
    not the beat-grid/rhythm-quantization the rest of this pipeline
    deliberately avoids. A rough BPM is far more forgiving of expressive,
    non-metronomic playing than trying to precisely locate every beat for
    measure notation would be, which is why this doesn't conflict with that
    earlier call.

    Unlike estimate_key() (run on the isolated stem for cleaner harmonic
    content), this should be run on the full pre-separation mix — drums/
    rhythm section give a much stronger, more reliable tempo signal than an
    isolated guitar stem, especially a fingerpicked one.

    Confidence is based on how consistent the detected beat spacing is: a
    steady tempo tracks cleanly, expressive rubato playing doesn't — cross-
    check against the source when confidence is Low.
    """
    import librosa

    y, sr = librosa.load(str(wav_path), sr=None, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    # Newer librosa returns tempo as a 1-element array, not a plain float;
    # np.asarray(...).item() extracts the scalar safely either way (a bare
    # float() on an ndim>0 array is deprecated and will error in a future
    # NumPy release).
    tempo = float(np.asarray(tempo).item())

    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    if len(beat_times) > 2:
        intervals = np.diff(beat_times)
        consistency = 1 - (intervals.std() / intervals.mean())
    else:
        consistency = 0.0

    if consistency > 0.85:
        confidence = "High"
    elif consistency > 0.6:
        confidence = "Medium"
    else:
        confidence = "Low"

    return round(tempo, 1), confidence


def parse_start_seconds(youtube_url: str) -> int | None:
    """Extract the start offset from a YouTube URL's t= param, in seconds.

    Handles plain seconds ("?t=120") and YouTube's "1h2m3s" style
    ("?t=1m20s", "?t=90s"). Returns None if no t param is present.
    """
    query = parse_qs(urlparse(youtube_url).query)
    values = query.get("t")
    if not values:
        return None
    raw = values[0]

    if raw.isdigit():
        return int(raw)

    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", raw)
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def download_audio(youtube_url: str, out_path: Path, start_seconds: int | None = None) -> Path:
    """Download audio via yt-dlp, trimming from start_seconds to the end of the
    track if given. Uses yt-dlp's --download-sections "*start-inf" syntax."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Run yt-dlp from the same environment as this script rather than whatever is first on PATH
    # (a stale PATH copy caused HTTP 403 on download).
    cmd = [sys.executable, "-m", "yt_dlp", "-x", "--audio-format", "wav", "-o", str(out_path)]
    if start_seconds is not None:
        cmd += ["--download-sections", f"*{start_seconds}-inf", "--force-keyframes-at-cuts"]
    cmd.append(youtube_url)
    subprocess.run(cmd, check=True)
    return out_path


def is_url(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://")


def convert_local_audio(src_path: Path, out_path: Path, start_seconds: int | None = None) -> Path:
    """Convert a local audio file (mp3 or otherwise) to wav via ffmpeg, trimming
    from start_seconds to the end if given."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if start_seconds is not None:
        cmd += ["-ss", str(start_seconds)]
    cmd += ["-i", str(src_path), str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path


def prepare_audio(source: str, out_path: Path, start_seconds: int | None = None) -> Path:
    """Prepare a wav file from either a YouTube URL or a local audio file path."""
    if is_url(source):
        return download_audio(source, out_path, start_seconds)
    return convert_local_audio(Path(source), out_path, start_seconds)


def probe_duration(wav_path: Path) -> float:
    """Return the duration of an audio file in seconds, via ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(wav_path)],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def separate_stems(wav_path: Path, stems_dir: Path, model: str = "htdemucs") -> Path:
    subprocess.run(["demucs", "-n", model, "-o", str(stems_dir), str(wav_path)], check=True)
    # Demucs writes to stems_dir/<model>/<track_name>/{vocals,drums,bass,other}.wav
    return stems_dir / model / wav_path.stem / "other.wav"


def transcribe(stem_path: Path, midi_dir: Path):
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import predict_and_save  # deferred: heavy import, only needed here

    # basic-pitch 0.3.0 calls the removed scipy.signal.gaussian; restore it as
    # an alias to scipy.signal.windows.gaussian rather than downgrading scipy
    # (torch/demucs depend on the newer scipy in this environment).
    import scipy.signal
    if not hasattr(scipy.signal, "gaussian"):
        import scipy.signal.windows
        scipy.signal.gaussian = scipy.signal.windows.gaussian

    # Use the bundled ONNX model rather than the default TF SavedModel — the
    # installed TensorFlow version can't load basic-pitch's bundled TF model
    # (raises "'_UserObject' object has no attribute 'add_slot'").
    model_path = build_icassp_2022_model_path(FilenameSuffix.onnx)

    midi_dir.mkdir(parents=True, exist_ok=True)
    predict_and_save(
        [str(stem_path)],
        str(midi_dir),
        save_midi=True,
        sonify_midi=False,
        model_or_model_path=model_path,
        save_model_outputs=False,
        save_notes=True,  # gives a CSV: start_time_s, end_time_s, pitch_midi, velocity, pitch_bend
    )


def load_notes(notes_csv: Path) -> pd.DataFrame:
    """Load the note-event CSV, keeping only start_time_s/end_time_s/pitch_midi/velocity.

    basic-pitch writes pitch_bend as an unquoted trailing list, so raw rows are ragged
    (a different number of comma-separated values per row) and don't parse as a normal
    CSV. We slice to the first four fields rather than parse pitch_bend: it's an
    undocumented internal contour bin index, not a semitone value, and there's no
    separate confidence score to pick a half-step vs. whole-step bend from it.
    """
    with open(notes_csv, newline="") as f:
        rows = list(csv.reader(f))
    header, data = rows[0][:4], [row[:4] for row in rows[1:]]
    df = pd.DataFrame(data, columns=header)
    df["start_time_s"] = df["start_time_s"].astype(float)
    df["end_time_s"] = df["end_time_s"].astype(float)
    df["pitch_midi"] = df["pitch_midi"].astype(int)
    df["velocity"] = df["velocity"].astype(int)
    return df


def filter_notes(
    df: pd.DataFrame,
    min_support: int = 6,
    buffer_semitones: int = 2,
    tuning: dict[int, int] | None = None,
    max_fret: int = 20,
) -> pd.DataFrame:
    """Drop likely non-guitar artifacts (stem-separation bleed, amp hum, transient
    noise) without hardcoding a fixed guitar pitch range.

    Builds a "core range" from pitches that recur often enough to be real playing
    (count >= min_support), then keeps anything within buffer_semitones of that
    range. Pitches outside it that only show up a handful of times are dropped as
    noise rather than a deliberate low/high note — this lets genuinely low/high
    passages (e.g. a dropped-tuning riff played throughout) survive, since they'll
    have real recurrence, while one-off glitches don't.

    If tuning is given, also drops anything below the lowest open string or above
    max_fret on the highest string — these are physically impossible on the
    instrument regardless of recurrence (e.g. a note below Drop D's open low
    string), which is a harder signal than statistical rarity alone.
    """
    counts = df.pitch_midi.value_counts()
    core = counts[counts >= min_support].index
    if core.empty:
        filtered = df
    else:
        low, high = core.min() - buffer_semitones, core.max() + buffer_semitones
        filtered = df[(df.pitch_midi >= low) & (df.pitch_midi <= high)]

    if tuning is not None:
        floor = min(tuning.values())
        ceiling = max(tuning.values()) + max_fret
        filtered = filtered[(filtered.pitch_midi >= floor) & (filtered.pitch_midi <= ceiling)]

    return filtered.reset_index(drop=True)


def group_into_slices(df: pd.DataFrame, gap_threshold: float = 0.08) -> list[pd.DataFrame]:
    """Group near-simultaneous notes (onsets within gap_threshold seconds) into
    chord slices; a monophonic note is a slice of size 1."""
    df = df.sort_values("start_time_s").reset_index(drop=True)
    slices, current, anchor = [], [], None
    for _, row in df.iterrows():
        if current and row.start_time_s - anchor > gap_threshold:
            slices.append(current)
            current = []
        if not current:
            anchor = row.start_time_s
        current.append(row)
    if current:
        slices.append(current)
    return slices


def fret_notes(
    df: pd.DataFrame,
    tuning: dict[int, int] = DROP_D_TUNING,
    max_fret: int = 20,
    gap_threshold: float = 0.08,
    barre_bonus: float = 0.5,
    string_adjacency_weight: float = 0.3,
    position_smoothing: float = 0.4,
) -> list[dict]:
    """Assign each note-slice to (string, fret) positions using a greedy idiomatic
    heuristic: minimize fret distance from the current hand position (a running
    average updated after each slice), with open strings costing nothing, plus
    a reward for multiple notes converging on the same fret (a barre chord), and
    a small nudge (fretted notes only) toward strings adjacent to whichever
    strings were just played — a phrase that deliberately stays on inner strings
    shouldn't get pulled onto a distant string just because the raw fret number
    happens to be lower there (confirmed against real recordings: the pure
    fret-distance heuristic kept reaching for the high e string on a riff that
    stays on the inner strings).

    For chords, this is a small constrained-assignment search (at most 6 strings,
    a handful of candidate strings per pitch) rather than picking each note's
    fret independently — two simultaneous notes can't share a string.

    The barre reward only counts notes whose pitch has no open-string option at
    all — this was validated against real recordings (real bug: an earlier
    version let the reward talk a note into abandoning an available open string
    just to match a neighboring fret, with no genuine barre justification).
    Excluding open-eligible notes from the reward calculation fixed that while
    preserving the search's ability to make genuine multi-note trade-offs (e.g.
    giving up one note's open string because it frees a much cheaper fret for
    another note in the same chord — the exhaustive search already did this
    correctly before the barre reward existed, and still does).

    Notes with no valid string/fret within max_fret are reported as 'unplayable'
    rather than silently dropped or forced onto an impossible position — this
    also catches chords with more simultaneous notes than usable strings, a
    signal of stem-separation bleed rather than real playing.

    position_smoothing controls how fast the running hand-position estimate
    reacts to a slice's own average fret (1.0 = jump straight to it, matching
    the original behavior; lower blends it with the prior estimate). Real bug,
    found via user-reported playability, not reasoning alone: a single
    anomalous high-fret note (often itself a transcription artifact) used to
    fully overwrite the position estimate, making the *next* note's high-fret
    option look artificially cheap and cascading into several seconds of
    wrong-position drift. Validated on a test song at the default 0.4:
    impossible-stretch count improved song-wide (109→102 before downstream
    self-correction, 24→20 after), not just in the specific passage that
    surfaced the bug.
    """
    open_pitches = set(tuning.values())
    slices = group_into_slices(df, gap_threshold)
    result = []
    current_pos = 0.0
    current_strings: set[int] = set()

    for rows in slices:
        pitches = [int(r.pitch_midi) for r in rows]
        candidates = [
            [(s, p - open_p) for s, open_p in tuning.items() if 0 <= p - open_p <= max_fret]
            for p in pitches
        ]

        # Score is (notes seated, barre_reward - cost): maximize how many notes
        # get a string first, then minimize position cost with a small credit
        # for barre convergence. Tuple comparison gives that priority for free.
        best_assignment, best_unplayable, best_score = [], list(pitches), (0, float("-inf"))

        def backtrack(i, used_strings, assignment, unplayable_here, cost_acc):
            nonlocal best_assignment, best_unplayable, best_score
            if i == len(pitches):
                frets = [f for _, f, p in assignment if f > 0 and p not in open_pitches]
                convergence = max(Counter(frets).values()) if frets else 0
                barre_reward = barre_bonus * max(0, convergence - 1)
                score = (len(assignment), barre_reward - cost_acc)
                if score > best_score:
                    best_score = score
                    best_assignment = list(assignment)
                    best_unplayable = list(unplayable_here)
                return

            for s, fret in candidates[i]:
                if s in used_strings:
                    continue
                # An open string costs nothing regardless of hand position — it
                # doesn't need the fretting hand at all, unlike every other fret.
                position_cost = 0.0 if fret == 0 else abs(fret - current_pos)
                # Small nudge toward strings adjacent to the last-used ones,
                # fretted notes only (open strings stay exempt, same as above).
                if fret == 0 or not current_strings:
                    string_cost = 0.0
                else:
                    string_cost = string_adjacency_weight * min(abs(s - cs) for cs in current_strings)
                assignment.append((s, fret, pitches[i]))
                used_strings.add(s)
                backtrack(i + 1, used_strings, assignment, unplayable_here, cost_acc + position_cost + string_cost)
                assignment.pop()
                used_strings.remove(s)

            # Also try leaving this note unassigned — either it has no
            # candidate string at all, or every candidate is already taken by
            # another note in this same chord. A chord with one unresolvable
            # collision should still seat everyone else, not be thrown away
            # wholesale (this was the bug: the old version only ever compared
            # *complete* assignments, so one unavoidable collision meant no
            # complete assignment existed and the whole chord fell back to empty).
            unplayable_here.append(pitches[i])
            backtrack(i + 1, used_strings, assignment, unplayable_here, cost_acc)
            unplayable_here.pop()

        backtrack(0, set(), [], [], 0.0)
        unplayable = best_unplayable

        frets_used = [f for _, f, _ in best_assignment if f > 0]
        if frets_used:
            # Blend toward this slice's average fret rather than jumping
            # straight to it — validated against real data (a test
            # song): a single anomalous high-fret note (often itself a
            # transcription artifact) used to fully overwrite current_pos,
            # which then made the *next* note's high-fret option look
            # artificially cheap by comparison, cascading into several
            # seconds of wrong-position drift before a strong low chord
            # forced a hard reset. Smoothing means one outlier nudges the
            # estimate instead of redirecting it; a genuinely sustained
            # position shift still comes through over a few slices.
            new_pos = sum(frets_used) / len(frets_used)
            current_pos = (1 - position_smoothing) * current_pos + position_smoothing * new_pos
        else:
            # Nothing fretted this slice (all open strings) — the hand isn't
            # anchored anywhere, so relax the position estimate toward neutral
            # rather than leaving a stale value from several notes ago.
            current_pos *= 0.5

        current_strings = {s for s, _, _ in best_assignment}

        result.append({
            "start": min(r.start_time_s for r in rows),
            "end": max(r.end_time_s for r in rows),
            "assignment": best_assignment,
            "unplayable": unplayable,
        })
    return result


def flag_harmonics(fretted: list[dict], harmonic_frets=(5, 7, 12, 19), max_duration: float = 0.3) -> None:
    """Mark single-note, short-duration slices landing exactly on a common natural
    harmonic fret as likely harmonics rather than fretted notes, in place."""
    for sl in fretted:
        assignment = sl["assignment"]
        if len(assignment) == 1 and (sl["end"] - sl["start"]) <= max_duration:
            _, fret, _ = assignment[0]
            if fret in harmonic_frets:
                sl["note"] = f"possible natural harmonic (fret {fret})"


def flag_impossible_stretches(
    fretted: list[dict],
    scale_length_mm: float = 648.0,
    max_stretch_mm: float = 100.0,
) -> None:
    """Flag chords whose simultaneously-fretted notes span more than a human
    hand can stretch at once, in place (adds sl['impossible_stretch'] = True).

    Deliberately scoped to *within one chord* only — a jump between two
    separate, non-overlapping chords isn't a hard physical impossibility the
    way a simultaneous multi-finger stretch is (the hand is free to move in
    the gap between them; the limiting factor there is comfort/tempo, which
    is a judgment call for human review, not a hard gate here).

    Uses physical fret distance, not raw fret count, since frets get closer
    together toward the body — a 4-fret span at frets 1-5 is a much bigger
    stretch than the same 4-fret span at frets 12-16. Distance from the nut
    to fret n on a scale length L is L * (1 - 1/2**(n/12)); span is the
    difference between two such distances. Defaults assume a ~25.5" (648mm)
    scale and a generous ~100mm max simultaneous stretch for an average
    hand — both rough heuristics, not measured against your specific
    guitars, so treat a flag as "worth a second look," not gospel.
    """
    for sl in fretted:
        if _chord_span_mm(sl["assignment"], scale_length_mm) > max_stretch_mm:
            sl["impossible_stretch"] = True


def _fret_distance_from_nut(fret: int, scale_length_mm: float) -> float:
    return scale_length_mm * (1 - 1 / (2 ** (fret / 12)))


def _chord_span_mm(assignment: list[tuple], scale_length_mm: float) -> float:
    fretted_positions = [f for _, f, _ in assignment if f > 0]
    if len(fretted_positions) < 2:
        return 0.0
    distances = [_fret_distance_from_nut(f, scale_length_mm) for f in fretted_positions]
    return max(distances) - min(distances)


def resolve_impossible_stretches(
    fretted: list[dict],
    tuning: dict[int, int] = DROP_D_TUNING,
    max_fret: int = 20,
    scale_length_mm: float = 648.0,
    max_stretch_mm: float = 100.0,
) -> None:
    """Self-correct flag_impossible_stretches() findings, in place, by trying
    an alternate string for whichever note is easiest to move.

    fret_notes()'s search only scores each note's distance from a running
    hand-position estimate — it never checks whether the notes in one chord
    are *simultaneously* reachable, so it can (and does, in practice) pick an
    assignment where every individual note looks cheap by that measure while
    the chord as a whole spans a stretch no hand can make. Confirmed against
    real data: a flagged note usually had a perfectly good alternate string
    available at a much lower fret (e.g. a note fretted at a distant high
    fret on one string when the same pitch was open or low-fret on another,
    unused string) — the running-position heuristic just never looked.

    For each flagged chord, tries reassigning each note in turn to any other
    open string that isn't already taken, keeping whichever substitution (a)
    brings the chord's span back under the threshold and (b) has the lowest
    resulting fret, on the theory that the simplest fix is usually right.
    Chords with no valid substitution are left flagged — a real, unresolved
    case worth a human's attention rather than forcing a bad fix.
    """
    open_pitches = set(tuning.values())
    for sl in fretted:
        if not sl.get("impossible_stretch"):
            continue
        assignment = sl["assignment"]
        used_strings = {s for s, _, _ in assignment}
        best = None
        for idx, (s, f, p) in enumerate(assignment):
            other_used = used_strings - {s}
            for alt_s, open_p in tuning.items():
                if alt_s in other_used:
                    continue
                alt_f = p - open_p
                if not (0 <= alt_f <= max_fret):
                    continue
                candidate = list(assignment)
                candidate[idx] = (alt_s, alt_f, p)
                if _chord_span_mm(candidate, scale_length_mm) <= max_stretch_mm:
                    if best is None or alt_f < best[2]:
                        best = (idx, alt_s, alt_f)
        if best is not None:
            idx, alt_s, alt_f = best
            _, _, p = assignment[idx]
            assignment[idx] = (alt_s, alt_f, p)
            sl["impossible_stretch"] = False
            note = sl.get("note", "")
            sl["note"] = (note + "; " if note else "") + "fret reassigned to resolve an impossible simultaneous stretch"


def drop_overtone_notes_causing_impossible_stretch(
    fretted: list[dict],
    df: pd.DataFrame,
    scale_length_mm: float = 648.0,
    max_stretch_mm: float = 100.0,
) -> None:
    """Second-pass self-correction, meant to run after resolve_impossible_stretches()
    on whatever it couldn't fix by re-fretting. For each still-flagged chord,
    checks whether dropping one of its likely_overtone-flagged notes brings
    the span back under the threshold — if so, removes that note from the
    assignment entirely rather than trying to re-fret it.

    This is a real, evidence-backed pattern, not a guess: validated on Wish
    You Were Here, 39 of 79 remaining impossible-stretch chords had a
    high-fret note sitting exactly 1-2 octaves above another note in the
    same chord — the same signature flag_octave_overtones() already looks
    for. A note that's both flagged as a likely overtone *and* physically
    impossible to fret alongside the rest of the chord is much more likely
    to be a missed overtone/bleed artifact than something you'd actually
    reach for — chord-fit and loudness alone (the critic's usual criteria)
    aren't enough here, since a note can satisfy both and still be
    unplayable in context. Playability overrides "looks legitimate."

    Only removes notes already flagged by flag_octave_overtones() — never
    invents a reason to drop a note that wasn't already under suspicion.
    """
    for sl in fretted:
        if not sl.get("impossible_stretch"):
            continue
        start, end = sl["start"], sl["end"]
        candidates = df[(df.start_time_s >= start - 1e-6) & (df.start_time_s <= end + 1e-6)]
        assignment = sl["assignment"]
        overtone_pitches = {
            p for _, _, p in assignment
            if len(candidates[candidates.pitch_midi == p]) and bool(candidates[candidates.pitch_midi == p].iloc[0].likely_overtone)
        }
        if not overtone_pitches:
            continue
        remaining = [entry for entry in assignment if entry[2] not in overtone_pitches]
        if _chord_span_mm(remaining, scale_length_mm) <= max_stretch_mm:
            dropped = [p for _, _, p in assignment if p in overtone_pitches]
            sl["assignment"] = remaining
            sl["impossible_stretch"] = False
            note = sl.get("note", "")
            sl["note"] = (note + "; " if note else "") + f"dropped overtone-flagged note(s) {dropped} to resolve an impossible simultaneous stretch"


def _pitch_class_fits_chord(pitch_class: int, chord_label: str) -> bool:
    """True if pitch_class belongs to chord_label's template (e.g. is B in
    Cmaj7?). Gives the benefit of the doubt (True) for 'N.C.'/unparseable
    labels — this is meant to catch clear non-fits, not penalize uncertainty."""
    if not chord_label or chord_label in ("N.C.", "?"):
        return True
    for root_len in (2, 1):
        root_txt, suffix = chord_label[:root_len], chord_label[root_len:]
        if root_txt in NOTE_NAMES and suffix in CHORD_TEMPLATES:
            root_pc = NOTE_NAMES.index(root_txt)
            return (pitch_class - root_pc) % 12 in CHORD_TEMPLATES[suffix]
    return True


def drop_isolated_off_chord_notes(
    fretted: list[dict],
    chords: list[str],
    df: pd.DataFrame,
    velocity_ratio: float = 0.75,
    context_window: int = 4,
) -> None:
    """Drop a single-note slice when its pitch class doesn't fit the
    *previous* slice's chord label and it's notably quieter than nearby
    material — a different, narrower category of noise than
    flag_octave_overtones() catches, since it doesn't require an exact
    octave relationship to another sounding note.

    Deliberately scoped to isolated single-note slices only, after a
    broader version (checking every note in every chord, not just isolated
    ones) was tried and directly disproven on real data — worth recording
    why, so this scope restriction doesn't get "fixed" back into the
    broader version without re-hitting the same problem:

    1. A genuinely new chord's first note(s) don't fit the *previous*
       chord almost by definition (that's what a chord change is) — a real
       open Em7 voicing (E2/G3/B3/E4, all open strings) had its E2 flagged
       for removal simply because E doesn't fit the Gadd9 chord that came
       right before it. Checking "fits the previous chord" is fine for a
       lone outlier against an otherwise-stable, ongoing chord, but breaks
       exactly at chord-change boundaries in a multi-note chord, where
       several notes legitimately arrive together and none of them need to
       fit what came before.
    2. Chord *labels* themselves are an approximation (major/minor
       ambiguity in particular) — a passage playing a real A-minor triad
       (A2/A3/C4) got labeled "A" (major) by label_chords(), which made the
       legitimate minor-3rd (C) look like it didn't fit, when the note was
       correct and the label was the imprecise one.

    Both false positives were exclusively in multi-note slices, where
    there's other real chord context for a stray note to be judged
    against unfairly. An isolated single note has no such competing
    context — it's compared only against separate, nearby slices' typical
    velocity, not against notes it happens to share a chord with — so ships
    only in this narrower form. One known accepted gap from restricting the
    scope this way: a second, separate detection of a genuinely spurious
    note that lands inside a larger simultaneous chord (rather than in its
    own isolated slice) won't be caught by this pass. That's an acceptable
    trade against the risk of removing real chord tones elsewhere.

    Falls back to checking the *next* slice's chord only when there is no
    previous slice (very start of a song) — checking forward in general is
    circular by construction, since label_chords()'s rolling window looks
    backward and can still include this note's own contribution.
    """
    for i, sl in enumerate(fretted):
        if len(sl["assignment"]) != 1:
            continue
        _, _, pitch = sl["assignment"][0]
        pc = pitch % 12
        if i > 0:
            if _pitch_class_fits_chord(pc, chords[i - 1]):
                continue
        elif i + 1 < len(chords) and _pitch_class_fits_chord(pc, chords[i + 1]):
            continue

        start, end = sl["start"], sl["end"]
        match = df[(df.start_time_s >= start - 1e-6) & (df.start_time_s <= end + 1e-6) & (df.pitch_midi == pitch)]
        if not len(match):
            continue
        velocity = match.iloc[0].velocity

        nearby_velocities = []
        for j in range(max(0, i - context_window), min(len(fretted), i + context_window + 1)):
            if j == i or len(fretted[j]["assignment"]) <= 1:
                continue
            for _, _, p in fretted[j]["assignment"]:
                m = df[(df.start_time_s >= fretted[j]["start"] - 1e-6) & (df.start_time_s <= fretted[j]["start"] + 1e-6) & (df.pitch_midi == p)]
                if len(m):
                    nearby_velocities.append(m.iloc[0].velocity)
        if not nearby_velocities:
            continue
        median_nearby = sorted(nearby_velocities)[len(nearby_velocities) // 2]
        if velocity <= median_nearby * velocity_ratio:
            note = sl.get("note", "")
            sl["assignment"] = []
            sl["note"] = (note + "; " if note else "") + (
                f"dropped isolated off-chord note (pitch {pitch}, velocity {velocity} "
                f"vs nearby median {median_nearby:.0f}) — fits neither neighboring chord"
            )


def drop_positional_outlier_from_impossible_stretch(
    fretted: list[dict],
    window: int = 5,
    scale_length_mm: float = 648.0,
    max_stretch_mm: float = 100.0,
) -> None:
    """Third-pass self-correction, meant to run after resolve_impossible_stretches()
    and drop_overtone_notes_causing_impossible_stretch() on whatever they
    couldn't fix. Uses the surrounding passage's actual hand position as a
    tiebreaker for which note in a still-flagged chord is the likely
    outlier, independent of whether that note happens to be flagged as an
    overtone — a note can be wrong without being an overtone artifact.

    Directly validated against real user feedback on a test song: flagged
    chords that paired a high-fret note with notes matching the surrounding
    passage's actual low position -- a strong signal the high note doesn't
    belong there, regardless of the overtone question.

    For each flagged slice, gathers the fretted (non-open) positions from up
    to `window` neighboring slices on each side, skipping any that are
    themselves still flagged (so one bad chord doesn't pollute the
    baseline), and takes the median as the local hand position. Then checks
    whether dropping whichever note in the flagged chord sits farthest from
    that position resolves the stretch. Only ever drops the single
    farthest-outlier note, and only when that alone resolves it — a chord
    needing more than one removal is left flagged rather than aggressively
    stripped down on a heuristic tiebreaker.
    """
    import statistics

    for i, sl in enumerate(fretted):
        if not sl.get("impossible_stretch"):
            continue

        local_frets = []
        for j in range(max(0, i - window), min(len(fretted), i + window + 1)):
            if j == i or fretted[j].get("impossible_stretch"):
                continue
            local_frets.extend(f for _, f, _ in fretted[j]["assignment"] if f > 0)
        if not local_frets:
            continue
        local_pos = statistics.median(local_frets)

        assignment = sl["assignment"]
        fretted_entries = [(idx, f) for idx, (_, f, _) in enumerate(assignment) if f > 0]
        if len(fretted_entries) < 2:
            continue
        outlier_idx = max(fretted_entries, key=lambda e: abs(e[1] - local_pos))[0]

        remaining = [entry for idx, entry in enumerate(assignment) if idx != outlier_idx]
        if _chord_span_mm(remaining, scale_length_mm) <= max_stretch_mm:
            dropped_pitch = assignment[outlier_idx][2]
            sl["assignment"] = remaining
            sl["impossible_stretch"] = False
            note = sl.get("note", "")
            sl["note"] = (note + "; " if note else "") + f"dropped pitch {dropped_pitch} as a positional outlier (local hand position ~fret {local_pos:.0f}) to resolve an impossible simultaneous stretch"


def flag_octave_overtones(
    df: pd.DataFrame,
    onset_tolerance: float = 0.1,
    trailing_tolerance: float = 0.35,
    max_velocity_excess: float = 1.15,
) -> pd.DataFrame:
    """Flag notes that are likely amp/instrument harmonic overtones of a
    lower note, rather than an independently played note.

    The 2nd harmonic of any note is exactly 1 octave up (2x frequency); the
    4th harmonic is exactly 2 octaves up (4x frequency) — both land on the
    same pitch class as the fundamental, just a different octave. A note
    gets flagged when some other note sits exactly 12 or 24 semitones below
    it and is at least roughly as loud (max_velocity_excess allows the
    "overtone" to be marginally louder than the fundamental, since a
    prominent 2nd harmonic is a real hallmark of harmonic-rich amp
    compression/"bloom" — it doesn't have to be quieter to be an overtone).

    The onset window is asymmetric on purpose, not just widened: a real
    harmonic/sympathetic-resonance overtone typically becomes audible
    *after* its fundamental is struck, as the initial pick transient decays
    and the ringing harmonic content becomes relatively more prominent — not
    necessarily within the same instant. `trailing_tolerance` (candidate
    starts up to this long after a lower note 12/24 semitones down) is
    wider than `onset_tolerance` (candidate starts up to this long *before*
    a lower note — kept tight, since an overtone preceding its own
    fundamental doesn't fit the physical story, only near-simultaneous
    detection jitter). Confirmed against a real missed case on an acoustic
    recording: a struck open D chord's octave-up overtone (D4) started
    ~0.28s after the fundamental (D3) — past the original 0.1s symmetric
    window, comfortably inside 0.35s.

    Adds a 'likely_overtone' column rather than removing anything: deliberate
    octave-doubled voicings are a real (if less common) guitar technique, so
    this is a candidate for the agent to weigh during review, not an
    automatic filter — most trustworthy when there's independent reason to
    expect harmonic-rich content on the source recording (e.g. a known
    compression-heavy tube amp, or, as here, sustained acoustic resonance).
    """
    df = df.sort_values("start_time_s").reset_index(drop=True)
    starts = df["start_time_s"].to_numpy()
    pitches = df["pitch_midi"].to_numpy()
    velocities = df["velocity"].to_numpy()
    n = len(df)
    flags = [False] * n

    # df is sorted by start time, so each note only needs to be compared
    # against a local sliding window -- avoids the full O(n^2) pairwise
    # scan, which was too slow on a song with 5000+ notes. Window is
    # asymmetric: reaches further back (trailing_tolerance, for a fundamental
    # that started earlier) than forward (onset_tolerance, jitter only).
    left = 0
    for i in range(n):
        while starts[i] - starts[left] > trailing_tolerance:
            left += 1
        right = i + 1
        while right < n and starts[right] - starts[i] <= onset_tolerance:
            right += 1
        for k in range(left, right):
            if k == i:
                continue
            interval = pitches[i] - pitches[k]
            if interval in (12, 24) and velocities[i] <= velocities[k] * max_velocity_excess:
                flags[i] = True
                break

    df = df.copy()
    df["likely_overtone"] = flags
    return df


def match_chord(
    pitch_classes: set[int],
    bass_pc: int | None = None,
    power_chord_extra_penalty: float = 0.75,
) -> str:
    """Match a set of pitch classes (0-11) against CHORD_TEMPLATES, scoring by
    how many template tones are present, penalizing missing/extra tones.

    If bass_pc (the pitch class of the lowest actually-sounding note) differs
    from the matched chord's root, the result is written as a slash chord
    ("D/F#", "Am/E") — real inversions/slash chords showed up in every
    reference tab checked against this pipeline, and without this the root+
    quality match alone was correct but silently dropped the bass note.

    power_chord_extra_penalty is the extra-note penalty used specifically
    when scoring the "5" (power chord) template, separate from the 0.75
    used for every other template. A 2-note template has the least room of
    any template to absorb incidental ringing (pedal tones, bleed, rolling-
    window noise from the previous chord) as legitimate matches — a bigger
    template can reinterpret one of those same extra notes as one of its
    own tones and dodge the penalty entirely, so the power chord loses the
    comparison even when it's the objectively simpler, correct reading.
    Confirmed as a real, structural bias (not a guess) on a power-chord-
    heavy song: "5" never won a single slice in an entire song where the
    user confirmed by ear it should have won constantly, because an
    omnipresent low-string pedal tone was almost always sitting in the
    window as an "extra" note against the 2-note template while 3-4 note
    templates could just absorb it. Lowering this penalty specifically for
    "5" (rather than globally) keeps the change scoped to exactly the
    template it's disadvantaging, rather than reshuffling scoring
    everywhere else the way the disproven recency-weighting attempt did.

    A recency-weighted version of the *general* scoring (pitch class -> decay-
    weighted score instead of a flat set) was tried separately as a fix for
    chord-label lag at chord changes and directly disproven: validated
    against real data, it relabeled 400 of 1427 slices (28%) across the
    whole song and *increased* total label changes (197 -> 225, more
    instability, not less) — and didn't even fix the original lagging case
    it was built for. The failure mode: the approach assumed a lingering
    pitch class was stale residue from an earlier chord, decaying over
    time, but the real culprit at the diagnosed case was a note being
    continuously, freshly re-struck (an open string ringing as color/pedal
    tone) — not stale at all, so nothing decayed, while the same weighting
    scheme reshuffled scoring everywhere else it didn't apply. That general
    approach is left as a documented open problem; this power-chord-specific
    penalty is a narrower, differently-scoped fix for a related but distinct
    symptom (small templates losing to big ones in a noisy window, not
    specifically about staleness or timing)."""
    if not pitch_classes:
        return "N.C."
    best_name, best_score, best_root = "?", float("-inf"), None
    for root in range(12):
        for suffix, intervals in CHORD_TEMPLATES.items():
            template = {(root + i) % 12 for i in intervals}
            matched = pitch_classes & template
            missing = template - pitch_classes
            extra = pitch_classes - template
            extra_penalty = power_chord_extra_penalty if suffix == "5" else 0.75
            score = len(matched) - 0.5 * len(missing) - extra_penalty * len(extra)
            if score > best_score:
                best_score, best_name, best_root = score, f"{NOTE_NAMES[root]}{suffix}", root
    if bass_pc is not None and bass_pc != best_root:
        best_name += f"/{NOTE_NAMES[bass_pc]}"
    return best_name


def label_chords(fretted: list[dict], window_s: float = 2.0, power_chord_extra_penalty: float = 0.75) -> list[str]:
    """A rough chord-progression label per slice, from a rolling window of
    recently-sounding pitch classes. Not meant to pin down exact chord-change
    boundaries — fingerpicked/arpeggiated chords legitimately share notes
    across a change — just a reference point for roughly when the voicing
    has shifted to a new chord.

    Known limitation, confirmed on real data, not yet fixed: the label can
    lag a real chord change by a second or more when the outgoing and
    incoming chords share tones, since every recently-sounding pitch class
    counts equally regardless of how long ago it last sounded. A
    recency-weighted version was tried and directly disproven (see
    match_chord()'s docstring) — the fix needs a better model of "is this
    lingering note stale residue or a continuously re-struck pedal tone,"
    not just decay-by-time, which is a real redesign rather than a
    parameter tweak."""
    labels = []
    for i, sl in enumerate(fretted):
        window_start = sl["start"] - window_s
        pcs = set()
        for j in range(i, -1, -1):
            if fretted[j]["end"] < window_start:
                break
            for _, _, pitch in fretted[j]["assignment"]:
                pcs.add(pitch % 12)
        # match_chord() supports slash-chord notation (see its docstring) given
        # a bass pitch class, but we don't pass one here yet: on solo guitar,
        # plenty of ordinary chord voicings have some open string ringing lower
        # than the nominal root without that being a real, deliberate bass-line
        # inversion (tested against real recordings: naive "lowest sounding
        # pitch = bass" labeled 60-80% of all slices as slash chords, mostly
        # incidental open strings in otherwise normal voicings, not the
        # deliberate sustained bass lines real slash chords in the reference
        # tabs turned out to be). Needs a better bass-detection heuristic
        # (e.g. sustain duration) before this is worth turning back on.
        labels.append(match_chord(pcs, power_chord_extra_penalty=power_chord_extra_penalty))
    return labels


def build_critic_handoff_table(
    fretted: list[dict],
    df: pd.DataFrame,
    chords: list[str],
) -> pd.DataFrame:
    """Flatten fret_notes() output into one row per assigned note, joined back
    against df for velocity/likely_overtone (fret_notes()'s assignment tuples
    carry only (string, fret, pitch), not the note-level evidence a critic
    pass needs) and against chords for the per-slice chord label. This is the
    artifact a separate critic pass consumes — the two agents don't share a
    conversation, so this file is the entire interface between them, same
    role as notes.csv/meta.json between the local phase and this one.

    Matches assignment pitches back to df rows by (slice time range, pitch);
    ambiguous only if a chord voices the same pitch twice, which fret_notes()
    can't produce (one note per string).
    """
    rows = []
    for sl, chord in zip(fretted, chords):
        start, end = sl["start"], sl["end"]
        candidates = df[(df.start_time_s >= start - 1e-6) & (df.start_time_s <= end + 1e-6)]
        for string, fret, pitch in sl["assignment"]:
            match = candidates[candidates.pitch_midi == pitch]
            velocity = float(match.iloc[0].velocity) if len(match) else None
            likely_overtone = bool(match.iloc[0].likely_overtone) if len(match) and "likely_overtone" in match.columns else False
            rows.append({
                "start_time_s": round(start, 3),
                "end_time_s": round(end, 3),
                "pitch_midi": pitch,
                "string": string,
                "fret": fret,
                "velocity": velocity,
                "likely_overtone": likely_overtone,
                "impossible_stretch": sl.get("impossible_stretch", False),
                "chord": chord,
            })
    return pd.DataFrame(rows)


def format_timestamp(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:04.1f}"


def render_tab_ascii(
    fretted: list[dict],
    string_labels: dict[int, str],
    chunk: int = 12,
    cell_width: int = 3,
    chord_labels: list[str] | None = None,
) -> str:
    """Render fret_notes() output as an ASCII tab grid, one block of `chunk`
    columns at a time, strings ordered high (1) to low (6) top-to-bottom.
    Each block is preceded by a [m:ss.s] timestamp of its first note, for
    syncing the tab back up to a specific moment in the source video.

    If chord_labels (from label_chords(), same length as fretted) is given,
    a "Chord: X" note is added next to the timestamp whenever the chord
    differs from the last one shown — a rough progression reference, not a
    label on every block."""
    strings = sorted(string_labels)
    rows = {s: [] for s in strings}
    for sl in fretted:
        frets_by_string = {s: f for s, f, _ in sl["assignment"]}
        for s in strings:
            cell = str(frets_by_string[s]) if s in frets_by_string else "-"
            rows[s].append(cell.ljust(cell_width, "-"))

    lines = []
    n = len(fretted)
    last_chord = None
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        header = f"[{format_timestamp(fretted[start]['start'])}]"
        if chord_labels is not None:
            chord = chord_labels[start]
            if chord != last_chord:
                header += f"  Chord: {chord}"
                last_chord = chord
        lines.append(header)
        for s in strings:
            lines.append(f"{string_labels[s]}|{''.join(rows[s][start:end])}|")
        lines.append("")
    return "\n".join(lines)


def transpose_notes(df: pd.DataFrame, semitones: int) -> pd.DataFrame:
    """Shift every note's pitch by a fixed number of semitones."""
    df = df.copy()
    df["pitch_midi"] = df["pitch_midi"] + semitones
    return df


def key_semitone_shift(source_key: str, target_key: str) -> int:
    """Compute the shortest signed semitone shift from source_key's tonic to
    target_key's tonic (each like 'D major'). Relies on the estimated source
    key being correct — confirm/override it first if you already know the
    song's actual key better than the audio-based estimate."""
    tonic_index = {name: i for i, name in enumerate(NOTE_NAMES)}
    src, tgt = source_key.split()[0], target_key.split()[0]
    diff = (tonic_index[tgt] - tonic_index[src]) % 12
    return diff - 12 if diff > 6 else diff


def suggest_transposition_strategy(semitones: int) -> str:
    """For guitar, shifting up is best done with a capo (no re-fretting, no risk
    of pushing notes out of range) — only shifting down actually requires
    recomputing fret positions, and can hit the floor of the lowest open string."""
    if semitones == 0:
        return "no change needed"
    if semitones > 0:
        return f"recommended: capo on fret {semitones}, play the original tab as-is"
    return (f"shifting down {abs(semitones)} semitone(s) requires re-fretting via "
            f"transpose_notes() + fret_notes(); some notes may fall below the "
            f"lowest open string and become unplayable")


def run_ingest_only(source: str, song_title: str, base: Path, start_seconds: int | None = None) -> Path:
    """Step 1 test harness: download/convert + trim only, no separation/transcription.
    Use this to validate timestamp parsing/trimming before running the full,
    slower pipeline. `source` is a YouTube URL or a local audio file path (mp3, etc).
    For YouTube URLs, start_seconds defaults to the URL's own ?t= param if not given."""
    if is_url(source):
        if start_seconds is None:
            start_seconds = parse_start_seconds(source)
        print(f"Parsed start offset: {start_seconds if start_seconds is not None else 'none (full track)'}")
    elif start_seconds is not None:
        print(f"Trimming local file from {start_seconds}s")

    wav = prepare_audio(source, base / "input" / f"{song_title}.wav", start_seconds)
    duration = probe_duration(wav)
    print(f"Prepared: {wav}")
    print(f"Resulting duration: {duration:.1f}s")
    if start_seconds is not None:
        print(f"(Requested trim start: {start_seconds}s — check this against the source's "
              f"total length to confirm the cut landed in the right place.)")
    return wav


def run_local_phase(source: str, song_title: str, start_seconds: int | None = None) -> Path:
    """Everything that needs the heavy ML stack (yt-dlp/ffmpeg, Demucs/torch,
    Basic Pitch/tensorflow+onnx, librosa) — run this locally via `tabenv`, not
    inside a cloud sandbox (different OS/architecture, plus cloud-IP YouTube
    downloads are unreliable).

    Writes a small handoff bundle — notes.csv + meta.json, no audio/model
    files — into handoff/<song_title>/, so a separate session (e.g. a Cowork
    agent) can pick up from there with just pandas/numpy, no heavy install.
    """
    base = Path("tab-pipeline-run")
    wav = run_ingest_only(source, song_title, base, start_seconds)
    duration = probe_duration(wav)

    other_stem = separate_stems(wav, base / "stems")
    # Basic Pitch names its output after the *stem's* filename ("other.wav" for
    # every song, since that's Demucs's fixed convention) rather than the song
    # title — so the midi output dir must be per-title, or a second song's
    # transcription collides with the first's and Basic Pitch refuses to
    # overwrite it.
    midi_dir = base / "midi" / song_title
    transcribe(other_stem, midi_dir)
    notes_csv = midi_dir / f"{other_stem.stem}_basic_pitch.csv"  # confirm actual filename Basic Pitch produces

    key, correlation = estimate_key(other_stem)
    tempo_bpm, tempo_confidence = estimate_tempo(wav)  # full mix, not the isolated stem

    handoff_dir = Path("handoff") / song_title
    handoff_dir.mkdir(parents=True, exist_ok=True)
    handoff_notes = handoff_dir / "notes.csv"
    handoff_notes.write_text(notes_csv.read_text())

    import json
    meta = {
        "source": source,
        "title": song_title,
        "duration_s": duration,
        "key_estimate": {"key": key, "correlation": correlation},
        "tempo_estimate": {"bpm": tempo_bpm, "confidence": tempo_confidence},
    }
    (handoff_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Local phase done. Handoff bundle ready: {handoff_dir.resolve()}")
    print(f"  notes.csv ({len(notes_csv.read_text().splitlines())} lines), meta.json")
    print("Next: run the guitar-tab skill (e.g. in Cowork) pointed at this project folder —")
    print(f"it picks up from {handoff_dir}/ instead of raw audio.")
    return handoff_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="YouTube URL (optionally with ?t=) or a local audio file path (mp3, etc)")
    parser.add_argument("title")
    parser.add_argument(
        "--start-seconds", type=int, default=None,
        help="Trim from this many seconds to the end. For YouTube URLs, defaults to the URL's own ?t= param.",
    )
    parser.add_argument(
        "--ingest-only", action="store_true",
        help="Only download/convert + trim, skip separation/transcription (for testing timestamp parsing)",
    )
    args = parser.parse_args()

    if args.ingest_only:
        run_ingest_only(args.source, args.title, Path("tab-pipeline-run"), args.start_seconds)
    else:
        run_local_phase(args.source, args.title, args.start_seconds)
