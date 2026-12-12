"""Direct MC-VLN evaluation with an OpenAI-compatible vision endpoint."""
from __future__ import annotations

import json
import os

from . import server
from .client import ChatClient


def mock_exchange(request):
    moves = (("forward", 5), ("right", 9), ("stop", 0))
    action, ticks = moves[min(request["step"], len(moves)) - 1]
    return dict(id=request["id"], step=request["step"], model=request["model"],
                mock=True, action=action, ticks=ticks, usage={}, elapsed_ms=0)


def main(argv=None):
    args = server.parse_args(argv, direct=True)
    # Keep the API credential out of subprocesses launched by the renderer.
    key = os.environ.pop("MCVLN_API_KEY", "")
    if args.mock:
        exchange = mock_exchange
    else:
        url = os.environ.get("MCVLN_API_URL")
        if not url:
            raise SystemExit("Set MCVLN_API_URL to a full /chat/completions endpoint or use --mock.")
        try:
            exchange = ChatClient(url, key, timeout=args.timeout).exchange
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    try:
        result = server.evaluate(args, exchange)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Evaluation failed: {exc}") from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
