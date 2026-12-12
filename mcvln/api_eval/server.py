"""One MC-VLN rollout. The model sees only the instruction, past actions and current RGB."""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import secrets
import sys

from PIL import Image

from . import validate_action
from ..capture import CaptureConfig, Observation, Pose, RouteFollower, create_backend
from ..dataset import load_sample

STOP_RADIUS = 0.75
TOKEN_KEYS = ("prompt_tokens", "completion_tokens")


def parse_args(argv=None, *, direct=False):
    parser = argparse.ArgumentParser(description=(
        "Run one MC-VLN episode with a vision model. Set MCVLN_API_URL and "
        "MCVLN_API_KEY, or use --mock to run offline." if direct else __doc__
    ))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory outside the dataset")
    parser.add_argument("--model", required=not direct,
                        help="Model name (optional for offline mock)" if direct else "Model name")
    parser.add_argument("--max-calls", type=int, default=1, help="Decision limit, default 1 (unscored)")
    parser.add_argument("--mock", action="store_true", help="Use simulated replies without network access")
    parser.add_argument("--replay", action="store_true", help="Use only the first recorded frame with --mock")
    if direct:
        parser.add_argument("--timeout", type=float, default=90, help="HTTP socket timeout in seconds")
    args = parser.parse_args(argv)
    if args.model is None and args.mock:
        args.model = "mock"
    if not args.model or not args.model.strip():
        parser.error("--model is required for real requests")
    if args.max_calls < 1:
        parser.error("--max-calls must be positive")
    if args.replay and (not args.mock or args.max_calls != 1):
        parser.error("--replay requires --mock and --max-calls 1")
    if args.out.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("--out must be outside the dataset")
    return args


def line(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"


def send(stream, prefix, data):
    stream.write(prefix + line(data).encode("utf-8"))
    stream.flush()


def receive(stream, request, mock):
    raw = stream.readline(16385)
    if not raw.endswith(b"\n") or len(raw) > 16384:
        raise RuntimeError("Incomplete or oversized model response")
    return validate_reply(json.loads(raw), request, mock)


def validate_reply(reply, request, mock):
    if (not isinstance(reply, dict) or type(reply.get("step")) is not int
            or reply.get("mock") is not mock
            or any(reply.get(k) != request[k] for k in ("id", "step", "model"))):
        raise ValueError("Mismatched model response")
    if "error" in reply:
        # Never copy raw provider errors, which can include private details.
        raise RuntimeError(f"Worker reported an error at step {request['step']}")
    action, ticks = reply.get("action"), reply.get("ticks")
    validate_action(action, ticks)
    usage = reply.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise ValueError("Invalid usage")
    tokens = {k: 0 if usage.get(k) is None else usage[k] for k in TOKEN_KEYS}
    if any(type(v) is not int or v < 0 for v in tokens.values()):
        raise ValueError("Invalid token count")
    elapsed = reply.get("elapsed_ms")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid elapsed_ms")
    return dict(action=action, ticks=ticks, usage=tokens, elapsed_ms=elapsed)


def save_image(obs, path):
    image = obs.rgb if isinstance(obs.rgb, Image.Image) else Image.fromarray(obs.rgb)
    if image.mode != "RGB":
        raise ValueError("Expected an RGB observation")
    image.save(path, "JPEG", quality=90)


def initial_observation(sample, replay, stack):
    if replay:
        folder = sample["capture_dir"]
        with (folder / "states.jsonl").open(encoding="utf-8") as states:
            first = json.loads(states.readline())
        if first["frame_id"] != 0 or first["image_path"] != "frames/000000.png":
            raise ValueError("Invalid first recorded frame")
        with Image.open(folder / "frames/000000.png") as image:
            return None, Observation(image.copy(), Pose(**first["pose"]), 0)

    # Only use recorded render parameters. Never import a factory from a dataset.
    recorded = sample["capture"]["config"]
    fields = ("seed", "render_width", "render_height", "time_of_day", "weather",
              "initial_pitch", "warmup_steps", "arrival_radius", "height_tolerance")
    config = CaptureConfig(sample["world_dir"], world_dir="save",
                           **{k: recorded[k] for k in fields if k in recorded})
    route = sample["route"]
    yaw = RouteFollower(route["path_world"], config).initial_yaw
    backend = create_backend(config)
    stack.callback(backend.close)
    return backend, backend.reset_route(route, initial_yaw=yaw, initial_pitch=config.initial_pitch)


def record(stream, obs, decision):
    action = obs.executed_action
    stream.write(line(dict(step=decision, sim_step=obs.sim_step, pose=obs.pose.to_dict(),
                           forward=int(action["forward"]) if action is not None else None,
                           camera=list(map(float, action["camera"])) if action is not None else None,
                           terminated=obs.terminated, truncated=obs.truncated)))
    if obs.terminated or obs.truncated:
        raise RuntimeError("Environment ended unexpectedly")


def rollout(args, decide):
    sample = load_sample(args.dataset, args.episode)
    route = sample["route"]
    path = route["path_world"]
    is_return = route.get("task") == "return_to_start"
    turnaround = path[route["turnaround_index"]] if is_return else None
    reached = False if is_return else None
    history = []
    tokens = dict.fromkeys(TOKEN_KEYS, 0)
    ending = "budget"
    with ExitStack() as stack:
        trace = stack.enter_context((args.out / "trajectory.jsonl").open("x", encoding="utf-8", buffering=1))
        decisions = stack.enter_context((args.out / "decisions.jsonl").open("x", encoding="utf-8", buffering=1))
        backend, obs = initial_observation(sample, args.replay, stack)
        record(trace, obs, 0)
        for step in range(1, args.max_calls + 1):
            frame = args.out / f"step_{step:06d}.jpg"
            save_image(obs, frame)
            request = dict(id=secrets.token_hex(16), step=step, model=args.model,
                           instruction=sample["instruction"]["text"], history=history[-12:],
                           jpeg=base64.b64encode(frame.read_bytes()).decode("ascii"))
            decision = decide(request)
            decisions.write(line(dict(id=request["id"], step=step, sim_step=obs.sim_step,
                                      frame=frame.name, **decision)))
            for key in TOKEN_KEYS:
                tokens[key] += decision["usage"][key]
            action, ticks = decision["action"], decision["ticks"]
            if args.replay or action == "stop":
                ending = "replay" if args.replay else "stop"
                break
            dyaw = {"left": -10.0, "right": 10.0, "forward": 0.0}[action]
            for _ in range(ticks):
                obs = backend.step({"forward": int(action == "forward"), "camera": [0.0, dyaw]})
                if obs.executed_action is None:
                    raise RuntimeError("Missing executed action")
                record(trace, obs, step)
                if is_return and math.dist(obs.pose.position, turnaround) <= STOP_RADIUS:
                    reached = True
            history.append(dict(action=action, ticks=ticks))
        save_image(obs, args.out / "final.jpg")

    distance = math.dist(obs.pose.position, path[-1])
    scored = not args.mock and args.max_calls > 1
    success = ending == "stop" and distance <= STOP_RADIUS and (not is_return or reached)
    return dict(episode=args.episode, model=args.model, mock=args.mock, replay=args.replay,
                max_calls=args.max_calls, calls=step, sim_steps=obs.sim_step, usage=tokens,
                stop_radius=STOP_RADIUS, final_distance=distance, turnaround_reached=reached,
                ending=ending, scored=scored, success=success if scored else None, out=str(args.out))


def _evaluate(args, decide):
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        summary = rollout(args, decide)
    except Exception as exc:
        failure = dict(episode=args.episode, model=args.model, mock=args.mock, replay=args.replay,
                       ending="error", error=type(exc).__name__, scored=False, success=None)
        (args.out / "summary.json").write_text(line(failure), encoding="utf-8")
        raise
    (args.out / "summary.json").write_text(line(summary), encoding="utf-8")
    return summary


def evaluate(args, exchange):
    """Run a callable model adapter with the same checks as the stream interface."""
    def decide(request):
        return validate_reply(exchange(request), request, args.mock)
    return _evaluate(args, decide)


def run(args, reader, writer):
    """Read one bounded reply for each observation on the standard I/O transport."""
    def decide(request):
        send(writer, b"MCVLN ", request)
        return receive(reader, request, args.mock)
    summary = _evaluate(args, decide)
    send(writer, b"MCVLN_RESULT ", summary)


def main():
    args = parse_args()
    # Keep the original pipes private. Native libraries and Java inherit only
    # null stdin and stderr, even when they bypass Python's stream objects.
    with os.fdopen(os.dup(0), "rb") as reader, os.fdopen(os.dup(1), "wb") as writer:
        with open(os.devnull, "rb") as null:
            os.dup2(null.fileno(), 0)
        os.dup2(2, 1)
        run(args, reader, writer)


if __name__ == "__main__":
    main()
