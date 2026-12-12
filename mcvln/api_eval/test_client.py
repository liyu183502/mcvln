"""Offline transport tests. All HTTP connections are mocks."""
import base64
import json
import unittest
from unittest.mock import patch

from . import client


URL = "https://example.invalid/v1/chat/completions"
LOOPBACK = "http://127.0.0.1:8000/v1/chat/completions"
JOB = dict(id="a" * 32, step=2, model="fixture", instruction="Walk to the junction.",
           history=[{"action": "left", "ticks": 2}],
           jpeg=base64.b64encode(b"\xff\xd8test\xff\xd9").decode())
STOP = '{"action":"stop","ticks":0}'


def answer(text=STOP, **fields):
    return json.dumps(dict(choices=[dict(message=dict(content=text))], **fields)).encode()


class ChatClientTests(unittest.TestCase):
    def setUp(self):
        self.https = self.enter_mock("HTTPSConnection")
        self.http = self.enter_mock("HTTPConnection")
        self.conn = self.https.return_value
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.response.read.return_value = answer()
        self.api = client.ChatClient(URL, "test-token")

    def enter_mock(self, name):
        replacement = patch.object(client, name)
        self.addCleanup(replacement.stop)
        return replacement.start()

    def test_payload_and_reply(self):
        self.response.read.return_value = answer('{"ticks":25, "action":"forward"}',
                                                 usage=dict(prompt_tokens=17, completion_tokens=6, total_tokens=23))
        result = self.api.exchange(JOB)
        self.assertIs(type(result["elapsed_ms"]), int)
        self.assertEqual(result, dict(id=JOB["id"], step=2, model=JOB["model"], mock=False,
                                      ticks=25, action="forward", elapsed_ms=result["elapsed_ms"],
                                      usage=dict(prompt_tokens=17, completion_tokens=6)))
        self.https.assert_called_once_with("example.invalid", None, timeout=90.0)
        args, kwargs = self.conn.request.call_args
        self.assertEqual(args, ("POST", "/v1/chat/completions"))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-token")
        payload = json.loads(kwargs["body"])
        self.assertEqual(set(payload), {"model", "messages"})
        self.assertEqual(payload["model"], JOB["model"])
        system, user = payload["messages"]
        self.assertEqual(system, {"role": "system", "content": client.PROMPT})
        text, image = user["content"]
        self.assertEqual(json.loads(text["text"]), {k: JOB[k] for k in ("instruction", "history")})
        self.assertEqual(image["image_url"]["url"], "data:image/jpeg;base64," + JOB["jpeg"])
        self.assertNotIn(b"test-token", kwargs["body"])
        self.assertNotIn(JOB["id"].encode(), kwargs["body"])
        self.conn.close.assert_called_once()

    def test_local_no_credentials_and_missing_usage(self):
        for host in ["localhost", "127.0.0.1", "[::1]"]:
            client.ChatClient(LOOPBACK.replace("127.0.0.1", host))
        self.http.return_value = self.conn
        result = client.ChatClient(LOOPBACK, timeout=4).exchange(JOB)
        self.http.assert_called_once_with("127.0.0.1", 8000, timeout=4)
        self.assertNotIn("Authorization", self.conn.request.call_args.kwargs["headers"])
        self.assertEqual(result["usage"], dict(prompt_tokens=0, completion_tokens=0))

    def test_configuration(self):
        for url in (URL+"?", URL+"?key=private", URL+"#", URL+"#path", URL+"s",
                    URL.replace("https", "http"), URL.replace("https", "file"),
                    URL.replace("example", "name:password@example"), URL.replace("example", "@example"),
                    LOOPBACK.replace("127.0.0.1", "localhost.invalid"), LOOPBACK.replace("8000", "99999"),
                    LOOPBACK.replace("127.0.0.1", "[::1]extra"), URL+"\n"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                client.ChatClient(url, "test-token")
        for value in [None, "", "a b", "\n"]:
            with self.assertRaises(ValueError):
                client.ChatClient(URL, value)
        for timeout in (True, 0, -1, float("nan"), float("inf"), 601):
            with self.assertRaises(ValueError):
                client.ChatClient(LOOPBACK, timeout=timeout)

    def test_bad_request_never_posts(self):
        for change in (dict(extra=1), dict(id="bad"), dict(step=True), dict(instruction=" "),
                       dict(history=[dict(action="right", ticks=10)]), dict(jpeg="////"),
                       dict(jpeg="not-base64"), dict(model=""), dict(step=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.api.exchange(JOB | change)
        self.https.assert_not_called()
        self.http.assert_not_called()

    def test_reject_malformed_answers(self):
        for raw in (b"invalid-private", b'{"choices":[]}', answer([]),
                    answer('{"action":"stop","ticks":0,"ticks":1}'),
                    answer('{"action":"stop","ticks":false}'), answer('{"action":"right","ticks":10}'),
                    answer('{"action":"forward","ticks":0}'), answer('{"action":"stop","ticks":0,"why":1}'),
                    answer(usage=[]), answer(usage={"prompt_tokens": -1}),
                    answer(usage={"completion_tokens": True})):
            self.response.read.return_value = raw
            with self.assertRaisesRegex(ValueError, "^Invalid visual model response$"):
                self.api.exchange(JOB)

    def test_no_retry_or_redirect(self):
        for status in (301, 307, 401, 429, 500):
            self.response.status = status
            with self.assertRaisesRegex(RuntimeError, f"HTTP {status}$"):
                self.api.exchange(JOB)
        self.assertEqual(self.conn.request.call_count, 5)
        self.response.read.assert_not_called()

    def test_size_and_timeout(self):
        self.response.read.return_value = b"x" * (1024*1024 + 1)
        with self.assertRaisesRegex(RuntimeError, "too large"):
            self.api.exchange(JOB)
        self.response.read.assert_called_once_with(1024*1024 + 1)
        self.conn.request.side_effect = TimeoutError("test-token")
        with self.assertRaisesRegex(RuntimeError, "^Chat Completions transport failed$"):
            self.api.exchange(JOB)
        self.assertEqual(self.conn.request.call_count, 2)
        self.assertEqual(self.conn.close.call_count, 2)


if __name__ == "__main__":
    unittest.main()
