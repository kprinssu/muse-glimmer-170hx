#!/bin/bash
# Build the serving image from public sources (the build context is empty).
#   serve/build.sh [tag]
set -euo pipefail
tag=${1:-vllm-kp-sm80:337d72efe}
docker build -t "$tag" "$(cd "$(dirname "$0")" && pwd)"
