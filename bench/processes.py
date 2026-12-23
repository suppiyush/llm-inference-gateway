"""Starts the gateway and the simulated workers as real processes, so one can be killed."""

import os
import subprocess
import sys
import time
import urllib.request


class Processes:
    def __init__(self, base_port: int, workers: tuple[dict, ...], gateway: dict) -> None:
        self.worker_ports = [base_port + 1 + i for i in range(len(workers))]
        self.worker_settings = workers
        self.gateway_url = f"http://127.0.0.1:{base_port}"
        self.running: dict[int, subprocess.Popen] = {}
        for index in range(len(workers)):
            self.start_worker(index)
        self.wait_for_workers()
        env = {f"GATEWAY_{name.upper()}": str(value) for name, value in gateway.items()}
        env["GATEWAY_WORKERS"] = ",".join(self.worker_url(i) for i in range(len(workers)))
        self._start("gateway.main:app", base_port, env)
        wait_until_up(f"{self.gateway_url}/health")

    def worker_url(self, index: int) -> str:
        return f"http://127.0.0.1:{self.worker_ports[index]}"

    def start_worker(self, index: int) -> None:
        settings = self.worker_settings[index]
        env = {f"SIM_{name.upper()}": str(value) for name, value in settings.items()}
        self._start("simworker.app:create_app", self.worker_ports[index], env)

    def wait_for_workers(self) -> None:
        for index in range(len(self.worker_ports)):
            wait_until_up(f"{self.worker_url(index)}/health")

    def kill_worker(self, index: int) -> None:
        """SIGKILL: the process gets no chance to finish or say goodbye."""
        process = self.running.pop(self.worker_ports[index])
        process.kill()
        process.wait()

    def _start(self, app: str, port: int, env: dict[str, str]) -> None:
        command = [sys.executable, "-m", "uvicorn", app, "--factory", "--port", str(port)]
        command += ["--log-level", "critical", "--no-access-log"]
        self.running[port] = subprocess.Popen(
            command, env=os.environ | env, stderr=subprocess.DEVNULL
        )

    def stop(self) -> None:
        for process in self.running.values():
            process.kill()
        for process in self.running.values():
            process.wait()


def wait_until_up(url: str, timeout_s: float = 20) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
