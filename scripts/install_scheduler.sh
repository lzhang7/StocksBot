#!/bin/zsh
# Install (or remove) the daily launchd job for callput-bot.
#
# Usage:
#   ./scripts/install_scheduler.sh            # install, runs daily at 13:30 local
#   ./scripts/install_scheduler.sh 14:00     # install, runs daily at 14:00 local
#   ./scripts/install_scheduler.sh --remove   # uninstall
#
# Default 13:30 local time (America/Los_Angeles) = 30 min after the US
# market close (16:00 ET), so the run sees the full day's bars.

set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$(command -v python3)"
LABEL="com.callputbot.daily"
PLIST="$HOME/Library/LaunchAgents/${LABEL}.plist"

if [[ "${1:-}" == "--remove" ]]; then
  launchctl unload "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed $LABEL daily job."
  exit 0
fi

TIME_STR="${1:-13:30}"
if [[ ! "$TIME_STR" =~ ^[0-9]{1,2}:[0-9]{2}$ ]]; then
  echo "Usage: $0 [HH:MM|--remove]" >&2
  exit 1
fi
HOUR="$(printf '%d' "${TIME_STR%%:*}")"
MINUTE="${TIME_STR##*:}"

mkdir -p "$HOME/Library/LaunchAgents" "$PROJ_DIR/data"

cat > "$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>            <string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PYTHON}</string>
    <string>${PROJ_DIR}/run.py</string>
    <string>run</string>
  </array>
  <key>WorkingDirectory</key> <string>${PROJ_DIR}</string>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>   <integer>${HOUR}</integer>
    <key>Minute</key> <integer>${MINUTE}</integer>
  </dict>
  <key>StandardOutPath</key>  <string>${PROJ_DIR}/data/scheduler.log</string>
  <key>StandardErrorPath</key><string>${PROJ_DIR}/data/scheduler.log</string>
</dict>
</plist>
PLIST_EOF

launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"
echo "Installed ${LABEL}: runs daily at ${TIME_STR} (python3 = ${PYTHON})."
echo "Log: ${PROJ_DIR}/data/scheduler.log"
echo "Note: launchd only fires while the Mac is awake; use pmset/energy"
echo "saver settings if the machine sleeps at that hour."