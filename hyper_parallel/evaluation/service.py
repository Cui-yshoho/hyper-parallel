# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Managed local inference services for policies using external transports."""

from __future__ import annotations

import secrets
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any

from hyper_parallel.trainer.config.target import Target


def _stop_server(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _wait_for_server(process: subprocess.Popen, readiness: Target, port: int, token: str, timeout: float) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Policy server exited during startup (code {process.returncode})")
        try:
            with readiness.build(ws_url=f"ws://127.0.0.1:{port}") as client:
                response = client.ping()
        except (ConnectionRefusedError, TimeoutError):
            sleep(0.5)
            continue
        if response.get("type") != "pong" or response.get("readiness_token") != token:
            raise RuntimeError(f"Unexpected policy service on localhost:{port}")
        return
    raise TimeoutError(f"Policy server did not become ready within {timeout} seconds")


class ManagedServicePolicy:
    """Keep a native policy client and its owned service in one rollout lifecycle."""

    def __init__(self, policy: Any, process: subprocess.Popen) -> None:
        """Own an initialized policy client and its service process."""
        self.policy = policy
        self.process = process
        self.closed = False

    def reset(self) -> None:
        """Reset the native inference client between episodes."""
        self.policy.reset()

    def act(self, observation: dict[str, Any], instruction: str) -> Any:
        """Forward an observation and instruction to the native client.

        Args:
            observation: Policy-ready observation fields.
            instruction: Task instruction.
        """
        return self.policy.act(observation, instruction)

    def close(self) -> None:
        """Close the client and stop its process even if client cleanup fails."""
        if self.closed:
            return
        self.closed = True
        try:
            self.policy.close()
        finally:
            _stop_server(self.process)


def launch_policy_service(
    server_module: str, server_options: dict[str, Any], client: Target, readiness: Target, *,
    config: dict[str, Any] | None = None, deploy_config: str | None = None, startup_timeout: float = 600,
) -> ManagedServicePolicy:
    """Launch a native policy service and bind a client after authenticated readiness.

    The native service accepts host, port, config and readiness-token arguments.
    The readiness client exposes ping and context-manager cleanup.

    Args:
        server_module: Native service module executed by the current interpreter.
        server_options: Additional native service command-line options.
        client: Deferred policy client accepting host and port.
        readiness: Deferred readiness client accepting ws_url.
        config: Default native service configuration.
        deploy_config: Optional YAML overriding the service configuration.
        startup_timeout: Maximum readiness wait in seconds.
    """
    if startup_timeout <= 0:
        raise ValueError("Policy service startup_timeout must be positive")
    # Native service configuration decoding is optional for local policies.
    from omegaconf import OmegaConf  # pylint: disable=import-outside-toplevel

    settings = OmegaConf.create(config or {})
    if deploy_config is not None:
        settings = OmegaConf.merge(settings, OmegaConf.load(deploy_config))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    token = secrets.token_hex(24)
    with TemporaryDirectory(prefix="hyper-policy-service-") as directory:
        config_path = Path(directory) / "deploy.yaml"
        OmegaConf.save(settings, config_path)
        command = [sys.executable, "-m", server_module]
        for name, value in server_options.items():
            command.extend([f"--{name}", str(value)])
        command.extend(["--config", str(config_path), "--host", "127.0.0.1", "--port", str(port),
                        "--readiness-token", token])
        process = subprocess.Popen(command)
        try:
            _wait_for_server(process, readiness, port, token, startup_timeout)
            policy = client.build(host="127.0.0.1", port=port)
        except BaseException:
            _stop_server(process)
            raise
    return ManagedServicePolicy(policy, process)
