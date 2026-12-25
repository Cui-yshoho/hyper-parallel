"""Fingerprint inputs from all shards and copy their Parquet schema for reproduction."""

import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

p = Path(os.environ["BENCH_DATA"])
out = Path(__file__).parent
for key, count in [("real_vlm", 320), ("precision_vlm_3200", 3200)]:
    files = sorted((p / key).glob("train-*.parquet"))
    assert files
    manifest = []
    for f in files:
        sha = hashlib.sha256()
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                sha.update(block)
        manifest.append(
            {
                "file": f.name,
                "rows": pq.ParquetFile(f).metadata.num_rows,
                "sha256": sha.hexdigest(),
            }
        )
    assert sum(f["rows"] for f in manifest) == count
    (out / (key + ".json")).write_text(json.dumps(manifest, indent=2))
    (out / "schema.arrow").write_bytes(
        pq.ParquetFile(files[0]).schema_arrow.remove_metadata().serialize().to_pybytes()
    )
