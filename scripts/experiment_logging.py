from contextlib import redirect_stdout
from datetime import datetime, timezone
from functools import wraps
from io import StringIO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def log_experiment(method, dataset):
    def decorate(train):
        @wraps(train)
        def wrapped(*args, **kwargs):
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
            log_dir = PROJECT_ROOT / "logs" / method / dataset
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{timestamp}.log"

            output = StringIO()
            try:
                with redirect_stdout(output):
                    return train(*args, **kwargs)
            finally:
                text = output.getvalue()
                log_path.write_text(text, encoding="utf-8")
                print(text, end="")

        return wrapped

    return decorate