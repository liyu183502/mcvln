"""MC-VLN visual navigation with direct or streamed model decisions."""

TICKS = {"forward": (1, 25), "left": (1, 9), "right": (1, 9), "stop": (0, 0)}


def validate_action(action, ticks):
    """Reject invalid control values before they reach the simulator."""
    if not isinstance(action, str) or action not in TICKS or type(ticks) is not int:
        raise ValueError("Invalid action or tick type")
    low, high = TICKS[action]
    if not low <= ticks <= high:
        raise ValueError("Invalid tick count")
