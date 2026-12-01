"""Console line in the "HH:MM:SS LEVEL - text" format (kept local so llm/ has no pipeline imports)."""
from datetime import datetime


def print_msg(msg_type: str = "INFO", content: str = "") -> None:
    current_time = datetime.now().strftime("%H:%M:%S")
    print(f"{current_time} {msg_type} - {content}")
