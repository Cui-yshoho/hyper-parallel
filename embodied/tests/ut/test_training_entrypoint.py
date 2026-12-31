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
from benchmarks.training import reasoner_report


@pytest.mark.parametrize("with_sdk", [False, True])
def test_plan(monkeypatch, tmp_path, capsys, with_sdk):
    """Dry runs include all model families and never launch a worker."""
    flags = ["--with-drivingsdk"] if with_sdk else []
    monkeypatch.setattr(sys, "argv", ["training", "--dry-run", "--output", str(tmp_path / "unused"), *flags])
    monkeypatch.delenv("SDK_WORK", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    bench.main()
    plan = capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    assert plan.count("benchmarks.training.suite ") == 5
    assert plan.count("benchmarks.training.official_perf ") == 12
    assert len(re.findall(r"^\[.*?\]$", plan, re.M)) == 12
    assert plan.count("benchmarks.training.drivingsdk.replay ") == (6 if with_sdk else 0)
    assert plan.count("benchmarks.training.drivingsdk.wam ") == (9 if with_sdk else 0)
    assert plan.count("benchmarks.training.drivingsdk.nano ") == (4 if with_sdk else 0)
    assert plan.count("--standalone-python") == 1
    assert plan.count("benchmarks.training.video_report ") == (4 if with_sdk else 2)
    assert plan.count("benchmarks.training.reasoner_report ") == (2 if with_sdk else 1)
    assert plan.count("--pair-only") == 1
    assert plan.count("benchmarks.training.prepare_videophy2 ") == 4
    for module in bench.VIDEO.values():
        assert plan.count(f"benchmarks.training.{module} drivingsdk ") == (4 if with_sdk else 0)
    if not with_sdk:
        assert "drivingsdk" not in plan and "SDK_WORK" not in plan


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
    monkeypatch.setattr(sys, "argv", ["training", "--models", "groot", "fastwam", "--output", str(root),
                                      "--with-drivingsdk"])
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
    assert set(summary["failures"]) == {"groot/official", "fastwam/native/drivingsdk"}
    assert set(summary["measured"]) == {"fastwam", "groot_n17"}
    html = (root / "EmbodiedBench.html").read_text()
    assert json.loads(re.search(r"^const measured = (.*?);$", html, re.M | re.S)[1]) == summary["measured"]
    assert "const driving = {};" in html and "const runs = {};" in html
    with pytest.raises(SystemExit) as repeat:
        bench.main()
    assert repeat.value.code == 2


@pytest.mark.parametrize("with_sdk", [False, True])
def test_complete_panel(monkeypatch, tmp_path, with_sdk):
    """Exercise all twelve comparison routes with synthetic validated worker outputs."""
    root = tmp_path / "run"
    flags = ["--with-drivingsdk"] if with_sdk else []
    monkeypatch.setattr(sys, "argv", ["training", "--output", str(root), *flags])
    for key in ("RAW", "COSMOS", "COSMOS_ROOT", "ASSET_ROOT"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.delenv("SDK_WORK", raising=False)

    def checkout(self, backend):
        assert with_sdk
        return tmp_path

    monkeypatch.setattr(bench.Task, "sdk_checkout", checkout)
    pairs = {}

    def worker(self, module, *args, **kwargs):
        name = "groot_n17" if self.model == "groot" else self.model
        if module.endswith("_report"):
            source = args[args.index("--source") + 1]
            pair = dict(steps=100, runs=runs, source=source)
            sdk = dict(source=source, baseline=runs, track="reference", runs=runs["reference"], max_abs=0)
            include = "--drivingsdk" in args or (module == "reasoner_report" and "--pair-only" not in args)
            bench._panel(args[args.index("--panel") + 1], {name: {"reference": pair}}, {name: sdk} if include else {})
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
    assert len(summary["measured"]) == 9
    assert sum(map(len, summary["measured"].values())) == 12
    panel = (root / "EmbodiedBench.html").read_text()
    if with_sdk:
        assert len(summary["driving"]) == 9
        assert summary["driving"]["pi05"]["track"] == "official"
        assert summary["driving"][bench.DROID]["track"] == "reference"
    else:
        assert summary["driving"] == {}
        assert "const driving = {};" in panel


@pytest.mark.parametrize("model", bench.VIDEO)
def test_unavailable_sdk_keeps_verified_video_pair(monkeypatch, tmp_path, model):
    """A requested SDK failure cannot discard the verified pair or inherit template scores."""
    root = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["training", "--models", model, "--with-drivingsdk", "--output", str(root)])
    monkeypatch.delenv("SDK_WORK", raising=False)
    for key in ("RAW", "COSMOS", "ASSET_ROOT"):
        monkeypatch.setenv(key, str(tmp_path))

    def worker(self, module, *args, **kwargs):
        if module.endswith("_report"):
            assert ("--pair-only" in args) == (module == "reasoner_report")
            assert "--drivingsdk" not in args
            pair = dict(source=args[args.index("--source") + 1], steps=100, runs={})
            bench._panel(args[args.index("--panel") + 1], {model: {"reference": pair}}, {})

    monkeypatch.setattr(bench.Task, "run", worker)
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 1
    summary = json.loads((root / "results.json").read_text())
    assert summary["failures"] == {f"{model}/reference/drivingsdk": "Set SDK_WORK"}
    assert summary["measured"][model]["reference"]["steps"] == 100
    assert summary["driving"] == {}
    assert "const driving = {};" in (root / "EmbodiedBench.html").read_text()
    assert "Set SDK_WORK" in (root / model / "run.log").read_text()


def test_reasoner_pair_only(monkeypatch, tmp_path):
    """The pair-only report still checks updates and clears only its own stale SDK result."""
    panel = tmp_path / "panel.html"
    model = reasoner_report.MODEL
    bench._panel(panel, {}, {model: {}, "fastwam": {"source": "other"}})
    repeats = [tmp_path / str(i) for i in range(3)]
    accuracy = tmp_path / "accuracy"
    mismatch = False

    def read(path, role, steps):
        assert role in ("nvidia", "world")
        assert steps == (100 if path.parent == accuracy else 60)
        env = dict(device="npu", torch_version="2.10", assets={})
        update = "different" if mismatch and role == "world" else "same"
        return env, [dict(step=i, sample=i, input_sha256="input", tokens=4, supervised=2, lr=1e-6, loss=1.0,
                          grad_norm=1.0, grad_sha256="grad", update_sha256=update, seconds=1.0, peak_mib=1)
                     for i in range(1, steps + 1)]

    monkeypatch.setattr(reasoner_report, "read_run", read)
    args = [accuracy, *repeats, "--pair-only", "--panel", panel, "--source", "current"]
    monkeypatch.setattr(sys, "argv", ["reasoner_report", *map(str, args)])
    reasoner_report.main()
    html = panel.read_text()
    driving = json.loads(re.search(r"^const driving = (.*?);$", html, re.M | re.S)[1])
    assert driving == {"fastwam": {"source": "other"}}
    measured = json.loads(re.search(r"^const measured = (.*?);$", html, re.M | re.S)[1])
    pair = measured[model]["reference"]
    assert pair["steps"] == 100 and pair["source"] == "current"
    assert pair["runs"] == {role: [[50, 2**20]] * 3 for role in ("reference", "worldtrainer")}
    mismatch = True
    with pytest.raises(ValueError, match="update_sha256"):
        reasoner_report.main()
    assert panel.read_text() == html
