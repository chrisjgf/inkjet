#!/usr/bin/env bash
# hold.sh NAME SECONDS   The command of a window you drive step by step over ssh: it keeps the window open until
# run/NAME.done appears, SECONDS pass, or the RAM guard fires. When it returns, window.sh restores the hybrid.
M=${MAYA_DIR:-$HOME/dev/llm/inkling-2-mini/maya}
NAME=${1:?name}; SECS=${2:?seconds}
rm -f "$M/run/$NAME.done"
end=$(( $(date +%s) + SECS ))
while [ ! -e "$M/run/$NAME.done" ] && [ ! -e "$M/run/ram.tripped" ] && [ "$(date +%s)" -lt "$end" ]; do sleep 5; done
if [ -e "$M/run/$NAME.done" ]; then echo "HOLD_DONE $NAME"; else echo "HOLD_ENDED_WITHOUT_DONE $NAME"; fi
