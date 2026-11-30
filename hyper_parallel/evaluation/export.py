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
"""Shared checkpoint restore and publication for deployable policies."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from torch import nn

from hyper_parallel.core.distributed_checkpoint.api import load
from hyper_parallel.core.distributed_checkpoint.filesystem_storage import FileSystemReader


def open_training_checkpoint(path: Path) -> FileSystemReader:
    """Require a completed HyperParallel checkpoint and open its reader."""
    metadata = path / ".metadata"
    if not metadata.is_file():
        raise FileNotFoundError(metadata)
    return FileSystemReader(path)


def load_policy_state(reader: FileSystemReader, state_dict: dict[str, Any]) -> None:
    """Fill a native model state dictionary from HyperParallel DCP on one process."""
    load({"model": state_dict}, storage_reader=reader, no_dist=True)


def restore_policy_model(reader: FileSystemReader, model: nn.Module) -> None:
    """Restore a complete native model using its existing state dictionary."""
    state_dict = model.state_dict()
    load_policy_state(reader, state_dict)
    model.load_state_dict(state_dict, strict=True)


@contextmanager
def stage_policy_export(output_dir: Path) -> Iterator[Path]:
    """Publish the output directory only after its weights and assets are ready."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / output_dir.name
        staged.mkdir()
        yield staged
        if output_dir.exists():
            raise FileExistsError(output_dir)
        staged.rename(output_dir)
