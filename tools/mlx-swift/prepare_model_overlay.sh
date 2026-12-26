#!/usr/bin/env bash
# Prepare a symlink overlay of the pinned Qwen3-TTS snapshot for the Swift MLX backend.
#
# Why: mlx-audio-swift's Qwen3TTSModel.fromModelDirectory generates `tokenizer.json`
# next to the weights (the HF snapshot has none). Loading the HF cache snapshot in place
# would mutate the shared cache and could change how the Python prescreen tokenizes on a
# later run. The overlay symlinks every checkpoint entry into .local/mlxswift/models/ so
# only tokenizer.json is written there. Weights and configs remain the same bytes.
#
# Usage:
#   tools/mlx-swift/prepare_model_overlay.sh [overlay-dir]
#
# Environment overrides:
#   MLX_TTS_MODEL_ID  (default mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit)
#   MLX_TTS_REVISION  (default 049ef77fe8816b536193c0c25f9a214d17921282)
#   HF_HUB_CACHE      (default ${HF_HOME:-$HOME/.cache/huggingface}/hub)
#
# The backend factory calls the same overlay logic automatically; this script is the
# explicit, inspectable equivalent for reproducing the model preparation step.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_ID="${MLX_TTS_MODEL_ID:-mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit}"
REVISION="${MLX_TTS_REVISION:-049ef77fe8816b536193c0c25f9a214d17921282}"
HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
REPO_DIR="models--${MODEL_ID//\//--}"
SNAPSHOT="$HF_HUB_CACHE/$REPO_DIR/snapshots/$REVISION"
# Match MLXModelSource.workingDirectory so separate revisions do not share generated files.
KEY="$(printf '%s|%s' "$SNAPSHOT" "$REVISION" | shasum -a 256 | cut -c1-16)"
OVERLAY="${1:-$ROOT/.local/mlxswift/models/qwen-$KEY}"

if [[ ! -f "$SNAPSHOT/config.json" ]]; then
  echo "error: pinned snapshot not found: $SNAPSHOT" >&2
  echo "       expected $MODEL_ID @ $REVISION under $HF_HUB_CACHE" >&2
  exit 1
fi

if [[ -L "$OVERLAY" || -L "$OVERLAY/speech_tokenizer" || "$OVERLAY" -ef "$SNAPSHOT" ]]; then
  echo "error: choose an independent working directory" >&2
  exit 1
fi

link_model_file() {
  local src="$1" dst="$2"
  if [[ -e "$dst" || -L "$dst" ]]; then
    if [[ ! -L "$dst" || ! "$src" -ef "$dst" ]]; then
      echo "error: existing overlay points to a different file: $dst" >&2
      exit 1
    fi
  else
    ln -s "$src" "$dst"
    echo "linked $dst -> $src"
  fi
}

mkdir -p "$OVERLAY"
for entry in "$SNAPSHOT"/* "$SNAPSHOT"/.[!.]*; do
  [[ -e "$entry" ]] || continue
  name="$(basename "$entry")"
  if [[ -d "$entry" ]]; then
    # Mirror directories as real directories with symlinked files. Symlinking the
    # whole `speech_tokenizer` directory makes Foundation directory enumeration fail
    # with ENOTDIR in the upstream Qwen3TTS loader.
    mkdir -p "$OVERLAY/$name"
    for child in "$entry"/* "$entry"/.[!.]*; do
      [[ -e "$child" ]] || continue
      child_name="$(basename "$child")"
      link_model_file "$child" "$OVERLAY/$name/$child_name"
    done
  else
    link_model_file "$entry" "$OVERLAY/$name"
  fi
done

echo "overlay ready: $OVERLAY"
echo "source snapshot: $SNAPSHOT"
echo "tokenizer.json in overlay: $([[ -f "$OVERLAY/tokenizer.json" ]] && echo present || echo 'absent (generated on first Swift load)')"
echo
echo "verify symlinks point into the pinned snapshot:"
find "$OVERLAY" -maxdepth 1 -type l -exec ls -l {} + | awk '{print "  " $9 " -> " $11}'
