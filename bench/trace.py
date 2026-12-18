import json
from dataclasses import asdict
from pathlib import Path


class TraceWriter:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w")

    def __call__(self, record):
        self.file.write(json.dumps(asdict(record)) + "\n")

    def close(self):
        self.file.close()
