"""Router for the Generator/Critic prototype (see README's "Multi-Agent
Prototype" section for the full design contract).

This never calls the Claude API — it only reads structured output already
produced by a Cowork skill invocation (the Critic's JSON) and computes the
routing decision (loop back to the Generator vs. proceed to human review),
tracking iteration caps along the way. You run the actual Generator/Critic
skills yourself in Cowork; this script just tells you what to do with the
result, so it costs nothing beyond the Cowork usage you're already spending
on the skill invocations themselves.

Usage:
    python3 router.py critic-result <title> <critic_output.json>
    python3 router.py human-revision <title>
    python3 router.py status <title>
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

CRITIC_LOOP_CAP = 3
HUMAN_LOOP_CAP = 5


def _state_path(title: str) -> Path:
    return Path("handoff") / title / "loop_state.json"


def _load_state(title: str) -> dict:
    path = _state_path(title)
    if path.exists():
        return json.loads(path.read_text())
    return {
        "critic_loop_count": 0,
        "human_loop_count": 0,
        "critic_loop_cap": CRITIC_LOOP_CAP,
        "human_loop_cap": HUMAN_LOOP_CAP,
        "history": [],
    }


def _save_state(title: str, state: dict) -> None:
    _state_path(title).write_text(json.dumps(state, indent=2))


def _log(state: dict, stage: str, detail: str) -> None:
    state["history"].append({
        "stage": stage,
        "detail": detail,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


def _print_listen_check_needed(critic: dict) -> None:
    entries = critic.get("listen_check_needed", [])
    if not entries:
        return
    print(f"{len(entries)} section(s) flagged for a listen — the pipeline can't resolve these from note data alone:")
    for entry in entries:
        lo, hi = entry.get("time_range_s", [None, None])
        print(f"  - {lo}s-{hi}s: {entry.get('pattern')}")
        print(f"      -> {entry.get('question')}")


def handle_critic_result(title: str, critic_json_path: Path) -> None:
    state = _load_state(title)
    critic = json.loads(critic_json_path.read_text())

    overall_status = critic.get("overall_status")
    notes = critic.get("notes_reviewed", [])
    ambiguous = [n for n in notes if n.get("verdict") == "ambiguous"]
    extraneous = [n for n in notes if n.get("verdict") == "confirmed-extraneous"]

    if overall_status == "needs-regeneration":
        state["critic_loop_count"] += 1
        if state["critic_loop_count"] > state["critic_loop_cap"]:
            _log(state, "critic", f"cap reached ({state['critic_loop_count']}/{state['critic_loop_cap']})")
            _save_state(title, state)
            print(f"CAP REACHED ({state['critic_loop_count']}/{state['critic_loop_cap']} critic loops).")
            print("Proceed to human review with the best attempt so far — flag these remaining issues inline:")
            for note in extraneous:
                print(f"  - t={note.get('start_time_s')}s pitch={note.get('pitch_midi')}: {note.get('rationale')}")
            _print_listen_check_needed(critic)
            return
        _log(state, "critic", f"loop {state['critic_loop_count']}/{state['critic_loop_cap']} — needs regeneration")
        _save_state(title, state)
        print(f"LOOP BACK TO GENERATOR (critic loop {state['critic_loop_count']}/{state['critic_loop_cap']}).")
        print("Re-invoke the guitar-tab skill with this feedback:")
        for line in critic.get("regeneration_notes", []):
            print(f"  - {line}")
        _print_listen_check_needed(critic)
        return

    _log(state, "critic", "pass — proceed to human review")
    _save_state(title, state)
    print("PROCEED TO HUMAN REVIEW.")
    if ambiguous:
        print(f"{len(ambiguous)} note(s) the Critic couldn't confidently resolve — check these yourself:")
        for note in ambiguous:
            print(f"  - t={note.get('start_time_s')}s pitch={note.get('pitch_midi')}: {note.get('rationale')}")
    else:
        print("No ambiguous notes flagged.")
    _print_listen_check_needed(critic)


def handle_human_revision(title: str) -> None:
    state = _load_state(title)
    state["human_loop_count"] += 1
    if state["human_loop_count"] > state["human_loop_cap"]:
        _log(state, "human", f"cap reached ({state['human_loop_count']}/{state['human_loop_cap']})")
        _save_state(title, state)
        print(f"CAP REACHED ({state['human_loop_count']}/{state['human_loop_cap']} human-revision loops).")
        print("Worth stepping back and deciding if this needs a different approach rather than another pass.")
        return
    _log(state, "human", f"revision {state['human_loop_count']}/{state['human_loop_cap']}")
    _save_state(title, state)
    print(f"LOOP BACK TO GENERATOR (human-revision loop {state['human_loop_count']}/{state['human_loop_cap']}).")
    print("Re-invoke the guitar-tab skill with your feedback. Note this re-enters the full chain — "
          "the revised output should go through the heuristic self-check and Critic again, not straight back to you.")


def handle_status(title: str) -> None:
    state = _load_state(title)
    print(json.dumps(state, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("critic-result", help="Process a Critic skill's JSON output")
    p1.add_argument("title")
    p1.add_argument("critic_json_path", type=Path)

    p2 = sub.add_parser("human-revision", help="Record that you're sending feedback back to the Generator")
    p2.add_argument("title")

    p3 = sub.add_parser("status", help="Show current loop state for a title")
    p3.add_argument("title")

    args = parser.parse_args()
    if args.command == "critic-result":
        handle_critic_result(args.title, args.critic_json_path)
    elif args.command == "human-revision":
        handle_human_revision(args.title)
    elif args.command == "status":
        handle_status(args.title)


if __name__ == "__main__":
    main()
