#!/usr/bin/env bash
# Shallow-clone upstream repos into references/github/
# Usage:
#   ./references/clone-references.sh           # all
#   ./references/clone-references.sh --core    # teaching spine only
#   ./references/clone-references.sh micrograd nanoGPT

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/references/github"
mkdir -p "$DEST"

# name|url
CORE=(
  "micrograd|https://github.com/karpathy/micrograd.git"
  "makemore|https://github.com/karpathy/makemore.git"
  "nn-zero-to-hero|https://github.com/karpathy/nn-zero-to-hero.git"
  "nanoGPT|https://github.com/karpathy/nanoGPT.git"
  "minGPT|https://github.com/karpathy/minGPT.git"
  "LLMs-from-scratch|https://github.com/rasbt/LLMs-from-scratch.git"
  "minbpe|https://github.com/karpathy/minbpe.git"
  "transformer-explainer|https://github.com/poloclub/transformer-explainer.git"
  "CircuitsVis|https://github.com/TransformerLensOrg/CircuitsVis.git"
  "TransformerLens|https://github.com/TransformerLensOrg/TransformerLens.git"
  "minimind|https://github.com/jingyaogong/minimind.git"
  "UER-py|https://github.com/dbiir/UER-py.git"
)

EXTRA=(
  "build-nanogpt|https://github.com/karpathy/build-nanogpt.git"
  "tiktoken|https://github.com/openai/tiktoken.git"
  "llm.c|https://github.com/karpathy/llm.c.git"
  "nanochat|https://github.com/karpathy/nanochat.git"
  "happy-llm|https://github.com/datawhalechina/happy-llm.git"
  "diy-llm|https://github.com/datawhalechina/diy-llm.git"
  "self-llm|https://github.com/datawhalechina/self-llm.git"
  "attn_vis|https://github.com/abisee/attn_vis.git"
  "llm-viz|https://github.com/bbycroft/llm-viz.git"
  "bertviz|https://github.com/jessevig/bertviz.git"
  "ecco|https://github.com/jalammar/ecco.git"
  "netron|https://github.com/lutzroeder/netron.git"
  "torchview|https://github.com/mert-kurttutan/torchview.git"
  "transformers.js|https://github.com/huggingface/transformers.js.git"
)

clone_one() {
  local name="${1%%|*}"
  local url="${1#*|}"
  local path="$DEST/$name"
  if [[ -d "$path/.git" ]]; then
    echo "[=] exists  $name  (pull --ff-only depth)"
    git -C "$path" pull --ff-only --depth 1 2>/dev/null || \
      echo "[!] pull skipped/failed $name (ok if shallow)"
    return 0
  fi
  if [[ -d "$path" ]]; then
    echo "[!] $path exists but not a git repo — skip"
    return 0
  fi
  echo "[+] clone   $name"
  if ! git clone --depth 1 "$url" "$path"; then
    echo "[x] FAILED  $name  $url"
    return 0
  fi
}

MODE="all"
FILTER=()
if [[ "${1:-}" == "--core" ]]; then
  MODE="core"
  shift || true
elif [[ $# -gt 0 ]]; then
  MODE="filter"
  FILTER=("$@")
fi

list=()
if [[ "$MODE" == "core" ]]; then
  list=("${CORE[@]}")
elif [[ "$MODE" == "filter" ]]; then
  all=("${CORE[@]}" "${EXTRA[@]}")
  for item in "${all[@]}"; do
    name="${item%%|*}"
    for f in "${FILTER[@]}"; do
      if [[ "$name" == "$f" ]]; then
        list+=("$item")
      fi
    done
  done
else
  list=("${CORE[@]}" "${EXTRA[@]}")
fi

echo "Destination: $DEST"
echo "Count: ${#list[@]}"
for item in "${list[@]}"; do
  clone_one "$item"
done

echo
echo "Done. Tree:"
ls -1 "$DEST" 2>/dev/null | sed 's/^/  /'
