"""Console messages in the pipeline's "HH:MM:SS LEVEL - text" format."""
from datetime import datetime


def _print_msg(msg_type: str = "INFO", content: str = "") -> None:
    current_time = datetime.now().strftime("%H:%M:%S")
    print(f"{current_time} {msg_type} - {content}")
