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

"""Exercise the training launcher without datasets, external trainers or NPU hardware."""

import json
import re
import subprocess
import sys

import pytest

from benchmarks.training import __main__ as bench


def test_plan(monkeypatch, tmp_path, capsys):
    """Dry runs include all model families and never launch a worker."""
    monkeypatch.setattr(sys, "argv", ["training", "--dry-run", "--output", str(tmp_path / "unused")])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    bench.main()
    plan = capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    assert plan.count("benchmarks.training.suite ") == 5
    assert plan.count("benchmarks.training.official_perf ") == 12
    assert plan.count("benchmarks.training.drivingsdk.replay ") == 6
    assert plan.count("benchmarks.training.drivingsdk.wam ") == 9
    assert plan.count("benchmarks.training.drivingsdk.nano ") == 4
    assert plan.count("--standalone-python") == 1
    assert plan.count("benchmarks.training.video_report ") == 2
    assert plan.count("benchmarks.training.reasoner_report ") == 1
    assert plan.count("benchmarks.training.nano_reasoner drivingsdk ") == 4


def test_environments(monkeypatch, tmp_path):
    """Preserve device allocation and isolate patched dependencies."""
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("FASTWAM_SDK_PYTHON", "/patched/python")
    monkeypatch.setenv("PYTHONPATH", "/unrelated")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw["env"])))
    worker = bench.Task("fastwam", tmp_path, False)
    worker.run("suite")
    worker.run("drivingsdk.wam", python=worker.python("sdk"), paths=[tmp_path])
    assert calls[1][0][0] == "/patched/python"
    assert calls[0][1]["ASCEND_RT_VISIBLE_DEVICES"] == "4"
    assert "/unrelated" not in calls[0][1]["PYTHONPATH"]
    assert str(tmp_path) not in calls[0][1]["PYTHONPATH"].split(":")
    assert str(tmp_path) in calls[1][1]["PYTHONPATH"].split(":")
    with pytest.raises(ValueError, match="visible NPUs"):
        bench.Task(bench.DROID, tmp_path, False).run("cosmos3_nano")


def test_isolated_failures(monkeypatch, tmp_path):
    """Reject a failed replay, keep a validated native pair and never inherit template scores."""
    root = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", ["training", "--models", "groot", "fastwam", "--output", str(root)])
    calls = []

    def worker(self, module, *args, **kwargs):
        calls.append(module)
        if module == "official" and args[0] == "compare":
            raise subprocess.CalledProcessError(1, module)

    def measure(path):
        key = "groot_n17" if path.name == "groot" else path.name
        runs = dict(reference=[[50, 1024]] * 3, worldtrainer=[[40, 1024]] * 3)
        return key, "native", dict(steps=100, runs=runs)

    monkeypatch.setattr(bench.Task, "run", worker)
    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(bench.Task, "sdk_checkout", lambda self, name: tmp_path)
    monkeypatch.setattr(bench, "compare", lambda *_: dict(model="fastwam", track="native", baseline={}))
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 1
    assert "official_perf" not in calls
    assert calls.count("drivingsdk.wam") == 3
    summary = json.loads((root / "results.json").read_text())
    assert set(summary["failures"]) == {"groot/official", "fastwam/native"}
    assert set(summary["measured"]) == {"fastwam", "groot_n17"}
    html = (root / "EmbodiedBench.html").read_text()
    assert json.loads(re.search(r"^const measured = (.*?);$", html, re.M | re.S)[1]) == summary["measured"]
    assert "const driving = {};" in html and "const runs = {};" in html
    with pytest.raises(SystemExit) as repeat:
        bench.main()
    assert repeat.value.code == 2


def test_complete_panel(monkeypatch, tmp_path):
    """Exercise all twelve comparison routes with synthetic validated worker outputs."""
    root = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["training", "--output", str(root)])
    for key in ("RAW", "COSMOS", "COSMOS_ROOT", "ASSET_ROOT", "SDK_WORK"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(bench.Task, "sdk_checkout", lambda self, backend: tmp_path)
    pairs = {}

    def worker(self, module, *args, **kwargs):
        name = "groot_n17" if self.model == "groot" else self.model
        if module.endswith("_report"):
            source = args[args.index("--source") + 1]
            pair = dict(steps=100, runs=runs, source=source)
            sdk = dict(source=source, baseline=runs, track="reference", runs=runs["reference"], max_abs=0)
            bench._panel(args[args.index("--panel") + 1], {name: {"reference": pair}}, {name: sdk})
        elif module in ("suite", "cosmos3_nano", "official_perf"):
            path = args[args.index("--output") + 1]
            key = path / self.model if module == "suite" else path
            pairs[key] = (name, path.name, dict(steps=100, runs=runs))

    def patched(base, directory):
        model, track, item = pairs[base]
        return dict(model=model, track=track, baseline=item["runs"], runs=runs["reference"], max_abs=0)

    runs = dict(reference=[[50, 1024]] * 3, worldtrainer=[[40, 1024]] * 3)
    monkeypatch.setattr(bench.Task, "run", worker)
    monkeypatch.setattr(bench, "measure", pairs.__getitem__)
    monkeypatch.setattr(bench, "compare", patched)
    bench.main()
    summary = json.loads((root / "results.json").read_text())
    assert not summary["failures"]
    assert len(summary["driving"]) == len(summary["measured"]) == 9
    assert sum(map(len, summary["measured"].values())) == 12
    assert summary["driving"]["pi05"]["track"] == "official"
    assert summary["driving"][bench.DROID]["track"] == "reference"
    assert (root / "EmbodiedBench.html").is_file()
