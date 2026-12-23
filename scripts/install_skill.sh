#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL_SRC="$REPO_ROOT/skills/code-to-worlds"
CANONICAL_DIR="$HOME/.agents/skills/code-to-worlds"

mkdir -p "$HOME/.agents/skills"
rm -rf "$CANONICAL_DIR"
cp -R "$SKILL_SRC" "$CANONICAL_DIR"

for target_root in "$HOME/.gemini/config/skills" "$HOME/.codex/skills" "$HOME/.claude/skills"; do
  mkdir -p "$target_root"
  rm -rf "$target_root/code-to-worlds"
  ln -sfn "$CANONICAL_DIR" "$target_root/code-to-worlds"
done

echo "Installed code-to-worlds skill into:"
echo "  Canonical: $CANONICAL_DIR"
echo "  Symlinks:  ~/.gemini/config/skills, ~/.codex/skills, ~/.claude/skills"
