"""Run FastAPI apps as real uvicorn servers on localhost ports, in background
threads, so tests exercise genuine HTTP/TCP between independent services.
"""

from __future__ import annotations

import socket
import threading
import time

import uvicorn


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class LiveServer:
    def __init__(self, app, port: int | None = None):
        self.port = port or free_port()
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port,
                                log_level="warning", lifespan="on")
        self.server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "LiveServer":
        self._thread.start()
        for _ in range(200):  # up to ~10s
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("uvicorn server did not start in time")

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(timeout=5)
