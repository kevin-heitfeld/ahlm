#!/bin/sh
# Pack the committed source (git HEAD) and benchmark packages for Colab (see colab/README.md).
# usage: sh colab/pack.sh [OUT_DIR] [DATA_PACKAGE ...]
#   OUT_DIR       default colab-upload/
#   DATA_PACKAGE  directories under data/, default synth-ambiguous
# Upload the contents of OUT_DIR to the Drive folder MyDrive/ahlm/.
set -e
cd "$(dirname "$0")/.."
out=${1:-colab-upload}
[ $# -gt 0 ] && shift
mkdir -p "$out"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "warning: uncommitted changes are not packed (git archive HEAD)" >&2
fi
git archive --format=tar.gz -o "$out/ahlm-src.tar.gz" HEAD
echo "$out/ahlm-src.tar.gz ($(git rev-parse --short HEAD))"
[ $# -eq 0 ] && set -- synth-ambiguous
for pkg in "$@"; do
    tar czf "$out/data-$pkg.tar.gz" -C data "$pkg"
    echo "$out/data-$pkg.tar.gz"
done
