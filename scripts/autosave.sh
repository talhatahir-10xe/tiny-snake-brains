#!/usr/bin/env bash
# Commits and pushes all work every 5 minutes, so nothing is lost if the laptop
# is switched off. Safe to run more than once (uses a lock file).
cd "$(dirname "$0")/.." || exit 1
exec 9>/tmp/tiny-snake-autosave.lock
flock -n 9 || { echo "autosave already running"; exit 0; }
while true; do
  if [ -n "$(git status --porcelain)" ]; then
    git add -A && git commit -qm "autosave $(date '+%Y-%m-%d %H:%M')" && git push -q origin HEAD 2>/dev/null
  fi
  sleep 300
done
