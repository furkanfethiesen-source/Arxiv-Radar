#!/usr/bin/env bash
# Commit and push arXiv Radar state files from CI.
# Usage: scripts/commit_state.sh "<commit message>" <file> [<file> ...]
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 \"<commit message>\" <file> [<file> ...]" >&2
  exit 2
fi

message="$1"
shift

branch="${GITHUB_REF_NAME:-$(git rev-parse --abbrev-ref HEAD)}"

git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"

for f in "$@"; do
  if [ -e "$f" ]; then
    git add "$f"
  fi
done

if git diff --staged --quiet; then
  echo "No state changes to commit."
  exit 0
fi

git commit -m "$message"

for attempt in 1 2 3; do
  if git pull --rebase --autostash origin "$branch" && git push origin "HEAD:$branch"; then
    echo "State pushed to $branch."
    exit 0
  fi
  echo "Push attempt $attempt failed; working tree status:" >&2
  git status --short >&2 || true
  echo "Retrying in $((attempt * 5))s..." >&2
  sleep $((attempt * 5))
done

echo "Failed to push state after 3 attempts." >&2
exit 1
