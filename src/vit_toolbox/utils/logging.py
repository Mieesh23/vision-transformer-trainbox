from datetime import datetime

def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")

def info(message: str) -> None:
    print(f"[INFO  {_ts()}] {message}")

def warn(message: str) -> None:
    print(f"[WARN  {_ts()}] {message}")

def error(message: str) -> None:
    print(f"[ERROR {_ts()}] {message}")
