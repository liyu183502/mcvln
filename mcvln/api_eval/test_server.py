"""Exercise the decision protocol without Minecraft or a network."""
import base64
import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from . import __main__ as cli, server
from ..capture import Observation, Pose


class Simulator:
    closed = False

    def reset_route(self, route, *, initial_yaw, initial_pitch):
        self.yaw, self.pitch = initial_yaw, initial_pitch
        self.x, self.y, self.z = route["path_world"][0]
        self.steps = 0
        return self.observe(None)

    def observe(self, action):
        image = Image.new("RGB", (12, 8), (50 * self.steps % 255, 0, 0))
        pose = Pose(self.x, self.y, self.z, self.yaw, self.pitch)
        return Observation(image, pose, self.steps, executed_action=action)

    def step(self, action):
        self.steps += 1
        self.yaw += action["camera"][1]
        self.x -= math.sin(math.radians(self.yaw)) * action["forward"]
        self.z += math.cos(math.radians(self.yaw)) * action["forward"]
        return self.observe(action)

    def close(self):
        self.closed = True


class ServerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        self.flags = ["--out", str(self.out), "--episode", "episode_000001", "--model", "test"]
        self.sim = Simulator()
        self.route = dict(path_world=[[0, 5, 0], [0, 5, 1], [0, 5, 2]])
        self.sample = dict(world_dir=self.root, capture_dir=self.root, route=self.route,
                           instruction={"text": "Go forward and stop."},
                           capture={"config": {"warmup_steps": 230, "seed": 44, "backend_factory": "bad"}})
        self.wire = io.BytesIO()

    def exercise(self, moves, *flags, limit=None):
        args = server.parse_args(self.flags + ["--max-calls", str(limit or len(moves)), *flags])
        replies = io.BytesIO()
        for step, (action, ticks) in enumerate(moves, 1):
            reply = dict(id=f"{step:032x}", step=step, model=args.model, action=action,
                         ticks=ticks, mock=args.mock, elapsed_ms=10, usage={"prompt_tokens": 2})
            replies.write(server.line(reply).encode())
        replies.seek(0)
        with patch.object(server, "load_sample", return_value=self.sample), \
                patch.object(server, "create_backend", return_value=self.sim) as factory, \
                patch.object(server.secrets, "token_hex", side_effect=[f"{i+1:032x}" for i in range(len(moves))]):
            server.run(args, replies, self.wire)
        if args.replay:
            factory.assert_not_called()
        else:
            self.assertTrue(self.sim.closed)
            config = factory.call_args.args[0]
            self.assertEqual((config.seed, config.warmup_steps, config.backend_factory), (44, 230, None))
            self.assertEqual(config.world_dir, self.root.resolve() / "save")
        *requests, result = self.wire.getvalue().splitlines()
        self.assertTrue(result.startswith(b"MCVLN_RESULT "))
        self.requests = [json.loads(line.removeprefix(b"MCVLN ")) for line in requests]
        summary = json.loads(result.split(b" ", 1)[1])
        self.assertEqual(summary, json.loads((self.out / "summary.json").read_text()))
        return summary

    def test_rollout(self):
        result = self.exercise([("left", 9), ("right", 9), ("forward", 2), ("stop", 0)])
        self.assertTrue(result["success"])
        self.assertEqual(result["usage"], {"prompt_tokens": 8, "completion_tokens": 0})
        self.assertEqual(result["sim_steps"], 20)
        trace = [json.loads(s) for s in (self.out / "trajectory.jsonl").read_text().splitlines()]
        self.assertEqual(len(trace), 21)
        self.assertEqual((trace[9]["pose"]["yaw"], trace[18]["pose"]["yaw"]), (-90, 0))
        self.assertEqual(set(self.requests[0]), {"id", "step", "model", "instruction", "jpeg", "history"})
        self.assertEqual(self.requests[0]["history"], [])
        self.assertEqual(self.requests[1]["history"], [{"action": "left", "ticks": 9}])
        self.assertEqual(base64.b64decode(self.requests[-1]["jpeg"]), (self.out / "final.jpg").read_bytes())
        self.assertNotEqual(self.requests[0]["jpeg"], self.requests[-1]["jpeg"])

    def test_direct_mock_cli(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(cli, "ChatClient") as api, \
                patch.object(server, "load_sample", return_value=self.sample), \
                patch.object(server, "create_backend", return_value=self.sim), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            cli.main(self.flags[:-2] + ["--mock", "--max-calls", "3"])
            api.assert_not_called()
        result = json.loads(output.getvalue())
        self.assertEqual((result["calls"], result["sim_steps"], result["ending"]), (3, 14, "stop"))
        self.assertEqual(result["model"], "mock")
        self.assertFalse(result["scored"])
        self.assertTrue(self.sim.closed)

    def test_direct_adapter_history_and_stop(self):
        args = server.parse_args(self.flags + ["--max-calls", "16"], direct=True)
        requests = []

        def exchange(req):
            requests.append(req)
            step = req["step"]
            action, ticks = ("forward", 2) if step == 1 else ("left", 1)
            if step == 14:
                action, ticks = "stop", 0
            return dict(id=req["id"], model=req["model"], step=step, mock=False,
                        action=action, ticks=ticks, elapsed_ms=1, usage={"completion_tokens": 2})

        with patch.object(server, "load_sample", return_value=self.sample), \
                patch.object(server, "create_backend", return_value=self.sim):
            summary = server.evaluate(args, exchange)
        self.assertEqual(len(requests), 14)
        self.assertEqual(requests[-1]["history"], [dict(action="left", ticks=1)] * 12)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["usage"]["completion_tokens"], 28)
        self.assertTrue(self.sim.closed)

    def test_direct_misconfiguration_fails_before_rendering(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(server, "create_backend") as setup:
            with self.assertRaisesRegex(SystemExit, "MCVLN_API_URL"):
                cli.main(self.flags)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(self.flags[:-2])
            setup.assert_not_called()
            self.assertFalse(self.out.exists())

    def test_budget_without_stop(self):
        result = self.exercise([("forward", 1), ("forward", 1)])
        self.assertEqual(result["ending"], "budget")
        self.assertEqual(result["final_distance"], 0)
        self.assertIs(result["success"], False)

    def test_single_call_not_scored(self):
        result = self.exercise([("forward", 2)])
        self.assertFalse(result["scored"])
        self.assertIsNone(result["success"])

    def test_mock_not_scored(self):
        result = self.exercise([("forward", 2), ("stop", 0)], "--mock")
        self.assertFalse(result["scored"])
        self.assertIsNone(result["success"])

    def return_route(self):
        self.route.update(task="return_to_start", turnaround_index=2)
        self.route["path_world"].extend([[0, 5, 1], [0, 5, 0]])

    def test_immediate_stop_does_not_pass_return(self):
        self.return_route()
        result = self.exercise([("stop", 0)], limit=4)
        self.assertFalse(result["turnaround_reached"])
        self.assertIs(result["success"], False)

    def test_turnaround_detected_within_action(self):
        self.return_route()
        result = self.exercise([("forward", 3), ("right", 9), ("right", 9), ("forward", 3), ("stop", 0)])
        self.assertTrue(result["turnaround_reached"])
        self.assertTrue(result["success"])

    def test_replay_only_first_frame(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            server.parse_args(self.flags + ["--replay"])
        (self.root / "frames").mkdir()
        Image.new("RGB", (10, 10)).save(self.root / "frames/000000.png")
        row = dict(frame_id=0, image_path="frames/000000.png", pose=Pose(0, 5, 0, 0, 0).to_dict())
        (self.root / "states.jsonl").write_text(server.line(row) + "never read this")
        result = self.exercise([("forward", 4)], "--mock", "--replay")
        self.assertEqual((result["ending"], result["sim_steps"], result["success"]), ("replay", 0, None))

    def test_bad_action_closes_backend(self):
        with self.assertRaises(ValueError):
            self.exercise([("right", 10)])
        self.assertTrue(self.sim.closed)
        self.assertEqual(self.sim.steps, 0)
        self.assertNotIn(b"MCVLN_RESULT", self.wire.getvalue())
        self.assertEqual(json.loads((self.out / "summary.json").read_text())["ending"], "error")

    def test_response_matching_and_limits(self):
        request = dict(id="a"*32, step=1, model="test")
        answer = dict(request, action="forward", ticks=25, mock=False, elapsed_ms=15,
                      usage={"prompt_tokens": None})
        for change in [dict(id="b"*32), dict(step=True), dict(mock=0), dict(model="other"),
                       dict(ticks=0), dict(ticks=True), dict(ticks=26), dict(action="chat"),
                       dict(action="stop", ticks=1), dict(action="left", ticks=10),
                       dict(usage={"prompt_tokens": -1}), dict(error="do not forward")]:
            with self.subTest(change=change), self.assertRaises((ValueError, RuntimeError)):
                server.receive(io.BytesIO(server.line(dict(answer, **change)).encode()), request, False)
        reply = server.receive(io.BytesIO(server.line(answer).encode()), request, False)
        self.assertEqual(reply["usage"], {"prompt_tokens": 0, "completion_tokens": 0})


if __name__ == "__main__":
    unittest.main()
