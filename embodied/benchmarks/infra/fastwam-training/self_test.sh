#!/usr/bin/env bash
set -euo pipefail
# Resolve relative paths from embodied/, including when launched from the task directory.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec python -m benchmarks.infra.fastwam "$@"
