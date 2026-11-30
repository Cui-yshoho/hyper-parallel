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
"""Inference service ownership and readiness failure cleanup."""

import subprocess
from unittest import TestCase
from unittest.mock import Mock, patch

from hyper_parallel.evaluation.service import ManagedServicePolicy, launch_policy_service
from hyper_parallel.trainer.config.target import Target


class TestManagedPolicyService(TestCase):
    """Exercise service lifecycle without loading model weights or a simulator."""

    def _targets(self, token: str = "token") -> tuple:
        ready = Mock()
        ready.__enter__ = Mock(return_value=ready)
        ready.__exit__ = Mock(return_value=False)
        ready.ping.return_value = {"type": "pong", "readiness_token": token}
        readiness_factory = Mock(return_value=ready)
        client_factory = Mock(return_value=Mock())
        return (Target(client_factory, target_path="tests.client"),
                Target(readiness_factory, target_path="tests.readiness"), client_factory)

    def test_ready_service_is_owned_until_close(self) -> None:
        """Validate the readiness token before exposing a client and stop the process once."""
        client, readiness, constructor = self._targets()
        process = Mock()
        process.poll.return_value = None
        with patch("hyper_parallel.evaluation.service.subprocess.Popen", return_value=process) as launch, \
                patch("hyper_parallel.evaluation.service.secrets.token_hex", return_value="token"):
            policy = launch_policy_service("native.server", {"device": "cpu"}, client, readiness)
        command = launch.call_args.args[0]
        self.assertIn("native.server", command)
        self.assertIn("--readiness-token", command)
        self.assertEqual(constructor.call_args.kwargs["host"], "127.0.0.1")
        policy.close()
        policy.close()
        constructor.return_value.close.assert_called_once_with()
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=10)

    def test_failed_readiness_and_client_construction_stop_the_process(self) -> None:
        """Clean up the service when readiness authentication or client startup fails."""
        for failure in ("token", "client"):
            with self.subTest(failure=failure):
                client, readiness, constructor = self._targets("wrong" if failure == "token" else "token")
                if failure == "client":
                    constructor.side_effect = RuntimeError("client startup failed")
                process = Mock()
                process.poll.return_value = None
                with patch("hyper_parallel.evaluation.service.subprocess.Popen", return_value=process), \
                        patch("hyper_parallel.evaluation.service.secrets.token_hex", return_value="token"):
                    with self.assertRaisesRegex(RuntimeError, "Unexpected|startup failed"):
                        launch_policy_service("native.server", {}, client, readiness)
                process.terminate.assert_called_once_with()
                process.wait.assert_called_once_with(timeout=10)

    def test_client_cleanup_failure_still_stops_server(self) -> None:
        """Release the service even when the upstream client's close method raises."""
        process = Mock()
        process.poll.return_value = None
        native = Mock()
        native.close.side_effect = RuntimeError("close failed")
        policy = ManagedServicePolicy(native, process)
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            policy.close()
        process.terminate.assert_called_once_with()
        policy.close()
        self.assertEqual(native.close.call_count, 1)

    def test_unresponsive_process_is_killed_after_graceful_shutdown_timeout(self) -> None:
        """Escalate shutdown when the owned service ignores termination."""
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("server", 10), None]
        ManagedServicePolicy(Mock(), process).close()
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)
