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

"""Run the Ascend training comparisons and publish verified results from this run only."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .drivingsdk import COMMITS
from .drivingsdk.report import compare
from .panel import TEMPLATE, measure
from .suite import MODELS, PUBLISH_STEPS

ROOT = Path(__file__).resolve().parents[2]
DROID = "cosmos3_nano"
VIDEO = {"cosmos3_reasoner_edge": "reasoner", "cosmos3_reasoner_nano": "nano_reasoner",
         "cosmos3_generator_edge": "generator"}
OFFICIAL = {"groot": "isaac", "pi05": "openpi"}
ALL = (*MODELS, DROID, *VIDEO)
SDK_REVISION = "7a93fc026bce5949a2263d1cc341968486dcfa61"
PATCHES = {"openpi": "Pi-0.5/openpi/openpi.patch", "isaac": "GR00T-N1.7/gr00t_n1d7.patch",
           "fastwam": "FastWAM/fastwam.patch", "openwam": "OpenWAM/OpenWAM.patch", "cosmos": "Cosmos3/cosmos3.patch"}
LOADER = "{num_workers: 2, prefetch_factor: 1}"


def _tracks(model):
    if model in OFFICIAL:
        return ("native", "official")
    if model == DROID:
        return ("independent", "reference")
    return ("reference",) if model in VIDEO else ("native",)


def _panel(path, results, sdk):
    """Remove all template measurements, including legacy single/DDP runs."""
    html = TEMPLATE.read_text(encoding="utf-8")
    for key, entries in (("measured", results), ("driving", sdk), ("runs", {})):
        data = json.dumps(entries, indent=2, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
        html, count = re.subn(rf"^const {key} = .*?;$", lambda _: f"const {key} = {data};", html, flags=re.M | re.S)
        if count != 1:
            raise ValueError(f"Invalid panel template: {key}")
    temp = path.with_suffix(".tmp")
    temp.write_text(html, encoding="utf-8")
    temp.replace(path)


class Task:
    """Isolate a model's worker environments and preserve its original evidence layout."""

    def __init__(self, model: str, output: Path, dry: bool):
        self.model = model
        self.output = output
        self.dry = dry
        self.env = os.environ.copy()
        self.cards = 8 if model in (DROID, "cosmos3_reasoner_nano") else 1
        self.world = self.python("world")
        self.ref = self.python("ref")

    def path(self, key: str) -> Path:
        """Read local assets without fetching or patching external repositories."""
        if self.dry and not self.env.get(key):
            return Path("$" + key)
        if not self.env.get(key):
            raise ValueError(f"Set {key}")
        path = Path(self.env[key]).expanduser().absolute()
        if not self.dry and not path.is_dir():
            raise ValueError(f"Invalid {key}: {path}")
        return path

    def sdk_checkout(self, backend: str) -> Path:
        """Fail closed if the unpatched upstream checkout was supplied as DrivingSDK."""
        workspace = self.path("SDK_WORK")
        checkout = workspace / backend
        if not self.dry:
            sdk = workspace / "DrivingSDK"
            for repo, expected in ((sdk, SDK_REVISION), (checkout, COMMITS[backend])):
                revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
                if revision != expected:
                    raise ValueError(f"Unexpected revision in {repo}")
            patch = sdk / "model_examples" / PATCHES[backend]
            subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(patch)], cwd=sdk, check=True)
            subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=checkout, check=True)
        return checkout

    def python(self, role: str) -> str:
        """Allow different dependency versions per model and worker role."""
        key = role.upper() + "_PYTHON"
        return self.env.get(self.model.upper() + "_" + key) or self.env.get(key) or sys.executable

    def run(self, module: str, *args, python=None, paths=(), cwd=ROOT, distributed=False, **extra) -> None:
        """Use fresh processes and scope every patched import to its SDK worker."""
        cmd = [python or self.world]
        if distributed:
            cmd.extend(["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8"])
        cmd.extend(["-m", "benchmarks.training." + module, *map(str, args)])
        if self.dry:
            print(shlex.join(cmd))
            return
        env = dict(self.env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONHASHSEED="42")
        env.setdefault("OMP_NUM_THREADS", "2")
        devices = env.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
        if len(devices) < self.cards:
            raise ValueError(f"{self.model} needs {self.cards} visible NPUs")
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(devices[:self.cards])
        env["PYTHONPATH"] = os.pathsep.join(map(str, (ROOT, ROOT / "src", *paths)))
        if not all(path.is_dir() for path in paths):
            raise ValueError(f"Missing worker import path: {paths}")
        env.update({k: str(v) for k, v in extra.items()})
        with (self.output / "run.log").open("a", encoding="utf-8") as log:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, cwd=cwd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

    def pair(self, track: str) -> Path:
        """Run the original alignment gate and timing for a single comparison."""
        base = self.output / track
        if self.model == DROID:
            root = self.path("COSMOS_ROOT")
            flags = ["--standalone-python", self.world] if track == "independent" else []
            self.run("cosmos3_nano", "--accuracy-steps", PUBLISH_STEPS, "--output", base, *flags,
                     python=self.ref, cwd=root, paths=[root])
        elif track == "official":
            target = OFFICIAL[self.model]
            capture = base / "accuracy"
            upstream = self.python(target)
            self.run("official", "capture", "--model", target, "--steps", PUBLISH_STEPS, "--output", capture)
            self.run("official", "compare", "--output", capture, python=upstream)
            for repeat in range(3):
                for side, python in (("reference", upstream), ("worldtrainer", self.world)):
                    self.run("official_perf", "--capture", capture, "--output", base,
                             "--side", side, "--repeat", repeat, python=python)
        else:
            flags = []
            if self.model in ("openwam_alpha", "fastwam"):
                flags = ["--resident-encoders", "text_encoder"]
                if self.model == "openwam_alpha":
                    flags.append("vae")
            self.run("suite", "--models", self.model, "--device", "npu", "--spatial", "--loader", LOADER,
                     "--reference-python", self.ref, "--output", base, *flags)
            base = base / self.model
        return base

    def patched(self, base: Path) -> Path:
        """Reproduce the SDK comparison only against its corresponding baseline."""
        out = self.output / "sdk"
        python = self.python("sdk")
        if self.model == DROID:
            root = self.sdk_checkout("cosmos")
            for slot in ("check", "0", "1", "2"):
                flags = ["--check"] if slot == "check" else []
                self.run("drivingsdk.nano", out / slot, *flags, python=python, distributed=True,
                         cwd=root, paths=[root], COSMOS_ROOT=root)
        elif self.model in OFFICIAL:
            pi = self.model == "pi05"
            root = self.sdk_checkout(OFFICIAL[self.model])
            paths = [root / "src"] if pi else [root, root.parent / "patcher"]
            flags = dict(DROP_MASKED_IMG="1", TRIM_LANG="1") if pi else {}
            for i in range(3):
                self.run("drivingsdk.replay", base / "accuracy", out / str(i), python=python, paths=paths, **flags)
        else:
            backend = "fastwam" if self.model == "fastwam" else "openwam"
            root = self.sdk_checkout(backend)
            for i in range(3):
                self.run("drivingsdk.wam", base / "performance/plan.json", out / str(i), python=python,
                         paths=[root / "src" if backend == "fastwam" else root], **{backend.upper() + "_ROOT": root})
        return out

    def video(self, source: str, *, sdk: bool = False) -> tuple:
        """Verify the primary video pair before starting an optional SDK-only pass."""
        module = VIDEO[self.model]
        edge = module == "reasoner"
        root = self.output
        weights = "Cosmos3-Nano-Reasoner" if self.cards == 8 else "Cosmos3-Edge"
        pretrained = self.path("ASSET_ROOT") / "hf_weights" / weights
        ref = "nvidia" if edge else "hf"
        if sdk:
            workers = [("drivingsdk", self.python("sdk"), [self.sdk_checkout("cosmos")])]
        else:
            workers = [(ref, self.ref, [self.path("COSMOS")] if edge else []), ("world", self.world, [])]
            for count in ([60, 100] if edge else [100 * self.cards]):
                self.run("prepare_videophy2", self.path("RAW"), root / f"data{count}", "--limit", count)
        directory = root / "sdk" if sdk and not edge else root
        repeats = ["run1", "run2", "run3"] if edge else ["0", "1", "2"]
        for slot in ["accuracy", *repeats]:
            steps = 100 if slot == "accuracy" else 60
            data = root / f"data{steps if edge else 100 * self.cards}"
            for role, python, paths in workers:
                flags = [] if role == ref else ["--reference", root / slot / ref]
                self.run(module, role, "--data", data, "--pretrained", pretrained, "--steps", steps,
                         "--output", directory / slot / role, *flags, python=python, paths=paths,
                         distributed=self.cards == 8)
        panel = root / "verified.html"
        if not self.dry:
            _panel(panel, {}, {})
        options = ["--panel", panel, "--source", source]
        if edge:
            if not sdk:
                options.append("--pair-only")
            self.run("reasoner_report", root / "accuracy", *(root / r for r in repeats), *options)
        else:
            if sdk:
                options.extend(["--drivingsdk", directory])
            self.run("video_report", self.model, root, *options)
        if self.dry:
            return None, None
        html = panel.read_text(encoding="utf-8")
        tables = {}
        for key in (("measured", "driving") if sdk else ("measured",)):
            match = re.search(rf"^const {key} = (.*?);$", html, re.M | re.S)
            if not match:
                raise ValueError(f"Missing {key} in video report")
            tables[key] = json.loads(match[1])[self.model]
        pair, patch = tables["measured"]["reference"], tables.get("driving")
        if pair["source"] != source or (sdk and patch["source"] != source):
            raise ValueError("Unexpected video report source")
        return pair, patch


def _execute(task, track, source, results, sdk, *, with_sdk=False):
    model = "groot_n17" if task.model == "groot" else task.model
    video = task.model in VIDEO
    if video:
        pair, _ = task.video(source)
    else:
        root = task.pair(track)
        if not task.dry:
            actual, scope, pair = measure(root)
            if (actual, scope) != (model, track):
                raise ValueError(f"Unexpected result {actual}/{scope}")
    if not task.dry:
        results.setdefault(model, {})[track] = dict(pair, source=source)
    if not with_sdk or track == "independent" or (task.model in OFFICIAL and track == "native"):
        return
    if video:
        _, patch = task.video(source, sdk=True)
    else:
        directory = task.patched(root)
        if not task.dry:
            patch = compare(root, directory)
            if patch["model"] != model:
                raise ValueError("Unexpected DrivingSDK model")
    if task.dry:
        return
    if patch["baseline"] != pair["runs"] or patch["track"] != track:
        raise ValueError("DrivingSDK and reference evidence differ")
    sdk[model] = dict(patch, source=source)


def main() -> None:
    """Run selected tasks sequentially; errors remain visible even if later tasks succeed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=ALL, default=ALL,
                        type=lambda name: "groot" if name == "groot_n17" else name)
    parser.add_argument("--output", type=Path, help="New run directory (defaults to a timestamped directory)")
    parser.add_argument("--with-drivingsdk", action="store_true", help="Also measure matched DrivingSDK references")
    parser.add_argument("--dry-run", action="store_true", help="Show worker commands without writing or launching")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicate model")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = (args.output or Path("outputs/training") / stamp).absolute()
    source = stamp
    if not args.dry_run:
        if root.exists():
            parser.error(f"Choose a new output directory: {root}")
        if any(k in os.environ for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")):
            parser.error("Start once with python, not torchrun")
        root.mkdir(parents=True)
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False)
        if revision.returncode == 0:
            source += " · " + revision.stdout.strip()
    results, sdk, failures = {}, {}, {}
    panel = root / "EmbodiedBench.html"
    for model in args.models:
        task = Task(model, root / model, args.dry_run)
        if not task.dry:
            task.output.mkdir()
        for track in _tracks(model):
            name = f"{model}/{track}"
            print(f"[{name}]", flush=True)
            try:
                _execute(task, track, source, results, sdk, with_sdk=args.with_drivingsdk)
            except (OSError, ValueError, RuntimeError, LookupError, TypeError, ImportError,
                    subprocess.SubprocessError, StopIteration) as exc:
                key = "groot_n17" if model == "groot" else model
                if track in results.get(key, {}):
                    name += "/drivingsdk"
                failures[name] = str(exc)
                log = task.output / "run.log"
                if not task.dry:
                    with log.open("a", encoding="utf-8") as stream:
                        print(f"{name}: {exc}", file=stream)
                print(f"{name}: {exc}; see {log}", file=sys.stderr)
            if not task.dry:
                summary = dict(source=source, measured=results, driving=sdk, failures=failures)
                (root / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
                if results:
                    _panel(panel, results, sdk)
    if not args.dry_run:
        print(panel if results else root / "results.json")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
