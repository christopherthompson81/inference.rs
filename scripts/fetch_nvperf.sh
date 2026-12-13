#!/usr/bin/env bash
# NVIDIA's NvPerf runtime (libnvperf_grfx_host.so, a GitHub release asset of NVIDIA/nvperf-core under NVIDIA's Nsight Perf
# SDK license, never committed) into the vulkan-kernel-kit cache, where VULKAN_KIT_COUNTERS finds it. Checksummed.
set -euo pipefail

VERSION=2026.4.1
SHA256=6364dcd6ec2ea15a8b5006b58566941963d74b471a8d6048d05242fad4a99a22
ASSET=nvperf-core-$VERSION-linux-x86_64.tar.xz
URL=https://github.com/NVIDIA/nvperf-core/releases/download/v$VERSION/$ASSET
DEST=${XDG_CACHE_HOME:-$HOME/.cache}/vulkan-kernel-kit/nvperf

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsSL -o "$work/$ASSET" "$URL"
echo "$SHA256  $work/$ASSET" | sha256sum -c --quiet
tar -xJf "$work/$ASSET" -C "$work"
root=$work/nvperf-core-$VERSION-linux-x86_64
mkdir -p "$DEST"
cp -L "$root/lib/x64/libnvperf_grfx_host.so" "$DEST/libnvperf_grfx_host.so"
cp "$root/LICENSE" "$root/LICENSING.md" "$root/NVIDIA Nsight Perf SDK License (28Sept2022).pdf" "$DEST/"
echo "NvPerf $VERSION in $DEST (its license beside it)"
