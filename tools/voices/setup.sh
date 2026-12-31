#!/bin/bash
# Prepare code dependencies only. Never fetch model weights or change the system toolchain.
set -euo pipefail
cd "$(dirname "$0")/../.."
argmax=.local/coreml/argmax-oss-swift
revision=65e902c3126d23ee1c0bfe1bbecea5216b108a68

fail() { printf 'error: %s\n' "$*" >&2; exit 1; }
require_tool() { command -v "$1" >/dev/null || fail "missing executable: $1"; }
check_platform() {
    [[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] ||
        fail 'use a native arm64 terminal on Apple Silicon'
    local version
    version=$(sw_vers -productVersion)
    [[ ${version%%.*} -ge 27 ]] || fail "macOS 27 or later required (found $version)"
    echo "macOS $version / arm64"
}

check_xcode() {
    local sdk
    xcodebuild -version || fail 'select full Xcode with the macOS 27 SDK'
    sdk=$(xcrun --sdk macosx --show-sdk-version)
    [[ ${sdk%%.*} -ge 27 ]] || fail "macOS SDK 27 or later required (found $sdk)"
    # Xcode can resolve the launcher even when the compiler is absent.
    xcrun --sdk macosx metal --version ||
        fail 'install the Metal Toolchain in Xcode Settings > Components'
    swift --version
}

prepare_swift() {
    require_tool git
    check_xcode
    [[ -s Package.resolved ]] || fail 'missing tracked Package.resolved'
    if [[ ! -e $argmax && ! -L $argmax ]]; then
        mkdir -p .local/coreml
        # Publish a fully checked out dependency only after the fetch succeeds.
        local staging
        staging=$(mktemp -d .local/coreml/argmax-fetch.XXXXXXXX)
        git -C "$staging" init -q
        git -C "$staging" remote add origin https://github.com/argmaxinc/argmax-oss-swift.git
        git -C "$staging" fetch --depth 1 --no-tags origin "$revision"
        git -C "$staging" checkout -q --detach "$revision"
        mv "$staging" "$argmax"
    fi
    [[ -e $argmax/.git && -f $argmax/Package.swift &&
        $(git -C "$argmax" rev-parse HEAD) == "$revision" ]] ||
        fail "expected argmax-oss-swift $revision at $argmax; existing files left untouched"
    git -C "$argmax" diff --quiet HEAD -- || fail "modified dependency at $argmax"
    swift package --force-resolved-versions resolve
}

check_metal() {
    local library=.build/release/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib
    [[ -s $library && $(head -c 4 "$library") == MTLB ]] ||
        fail "missing or invalid $library; build voice-bench-mlx with Swift Build and the Metal Toolchain"
    echo "MLX Metal library found at $library"
}

[[ $# == 1 ]] || fail 'usage: setup.sh doctor|swift|metal'
check_platform
case "$1" in
    doctor)
        require_tool uv
        require_tool curl
        require_tool git
        uv --version
        git --version
        sysctl machdep.cpu.brand_string hw.memsize || echo 'hardware details unavailable' >&2
        df -h .
        uptime
        pmset -g batt
        check_xcode
        ;;
    swift) prepare_swift ;;
    metal) check_metal ;;
    *) fail 'usage: setup.sh doctor|swift|metal' ;;
esac
