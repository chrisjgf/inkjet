#!/usr/bin/env bash
# capped.sh CMD...   Run CMD on titan OUTSIDE a GPU window without risking the hybrid.
# The hybrid's RAM guard stops the hybrid the moment MemAvailable is under 12 GiB, and with the hybrid loaded only
# about 16 GiB is available. So: refuse to start under 15.4 GiB, and run CMD in a cgroup capped at 3 GiB.
set -uo pipefail
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
if [ "$avail" -lt 15400 ]; then
  echo "capped.sh: MemAvailable ${avail} MiB < 15400 MiB: not starting (the hybrid's guard trips at 12 GiB)" >&2
  exit 75
fi
exec systemd-run --user --scope --quiet -p MemoryMax=3G -p MemorySwapMax=0 -- "$@"
