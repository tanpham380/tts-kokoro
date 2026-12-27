#!/usr/bin/env bash
# Backup and restore the persistent state of the VieNeu-TTS server.
#
# The server keeps these on disk and they must survive replica restarts:
#
#   data/vieneu.db     the SQLite store: voice registry + training jobs
#   data/train/        one directory per training job: raw clips, adapter,
#                      merged model, held-out test wavs
#   data/voices.json   legacy registry file, included only while it still
#                      exists (the first startup migrates it into SQLite
#                      and drops it)
#
# Usage:
#   ./scripts/backup_data.sh backup [DEST_DIR]     # default: ./backups
#   ./scripts/backup_data.sh restore ARCHIVE.tar.gz
#
# Backup writes a timestamped tar.gz and prints its path. Restore extracts
# the archive over the data directory (stop the server first: the registry
# hot-reloads under a lock, but a running trainer could be mid-write).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"
MODE="${1:-backup}"

case "$MODE" in
  backup)
    DEST="${2:-$ROOT/backups}"
    mkdir -p "$DEST"
    STAMP="$(date +%Y%m%d-%H%M%S)"
    ARCHIVE="$DEST/voices-data-$STAMP.tar.gz"
    # Tar whatever exists: the SQLite store and job dirs always, the legacy
    # JSON registry only until the first startup has migrated it away.
    PATHS=()
    for candidate in data/vieneu.db data/train data/voices.json; do
      [ -e "$ROOT/$candidate" ] && PATHS+=("$candidate")
    done
    if [ ${#PATHS[@]} -eq 0 ]; then
      echo "nothing to back up under $DATA" >&2
      exit 1
    fi
    tar -czf "$ARCHIVE" -C "$ROOT" "${PATHS[@]}"
    echo "$ARCHIVE"
    ;;
  restore)
    ARCHIVE="${2:?usage: backup_data.sh restore ARCHIVE.tar.gz}"
    [ -f "$ARCHIVE" ] || { echo "no such archive: $ARCHIVE" >&2; exit 1; }
    tar -xzf "$ARCHIVE" -C "$ROOT"
    echo "restored into $ROOT/data"
    ;;
  *)
    echo "unknown mode: $MODE (use backup or restore)" >&2
    exit 1
    ;;
esac