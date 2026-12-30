#!/bin/bash
# Alfred watchdog — restart, then alert, for all alfred services.
# 1. Auto-fix: clear a stale PID file and restart the unit (every run).
# 2. Inbox alert: one note when a unit first fails to restart, one when it
#    recovers. Runs in between stay quiet.
# Runs every 5 minutes via alfred-watchdog.timer.

set -euo pipefail

INBOX="/mnt/external/obsidian-vault/inbox"
WORK_DIR="/home/rippere/alfred-v2"

# ── dead-man's switch heartbeat ───────────────────────────────────────────────
# Touched at the start of EVERY run (including game-guard early exits) so a
# separate low-frequency check (scripts/alfred-heartbeat-check.sh, run via
# ledger-collect.service's ExecStartPre=) can alert if the watchdog itself
# stops running — the one failure the watchdog can't report on its own.
HEARTBEAT_FILE="${XDG_STATE_HOME:-$HOME/.local/state}/alfred/watchdog.heartbeat"
mkdir -p "$(dirname "$HEARTBEAT_FILE")"
touch "$HEARTBEAT_FILE"

# Units with an open incident (alert note already written), one per line.
# Written and read only by this script.
ALERTED_FILE="${XDG_STATE_HOME:-$HOME/.local/state}/alfred/watchdog.alerted"
touch "$ALERTED_FILE"

# ── game-guard awareness ──────────────────────────────────────────────────────
# ollama-game-guard intentionally pauses the alfred fleet while a game runs and
# re-enforces the pause every 5s — healing mid-game just creates the recursive
# heal-vs-pause storm observed 2026-06-04. Skip entirely while the pause is in
# effect. Mode semantics mirror the guard: off → guard disabled, heal normally;
# on → forced GPU-free, fleet is MEANT to be down; auto → detect a live game.
GUARD_MODE_FILE="${XDG_STATE_HOME:-$HOME/.local/state}/ollama-game-guard/mode"
_game_active() {
    local mode
    mode="$(cat "$GUARD_MODE_FILE" 2>/dev/null || echo auto)"
    [[ "$mode" == "off" ]] && return 1
    [[ "$mode" == "on" ]] && return 0
    pgrep -f 'reaper.*SteamLaunch AppId=' >/dev/null 2>&1 && return 0
    # Minecraft client JVM — must match ollama-game-guard's game_running() or
    # the watchdog heals what the guard is pausing (storm seen 2026-10-09).
    pgrep -f 'java.*(org\.prismlauncher\.EntryPoint|org\.multimc\.EntryPoint|net\.minecraft\.client\.main\.Main)' >/dev/null 2>&1 && return 0
    gamemoded -s 2>/dev/null | grep -q 'gamemode is active' && return 0
    return 1
}
if _game_active; then
    echo "[watchdog] game active — fleet intentionally paused by game-guard; skipping"
    exit 0
fi

# ── service roster ────────────────────────────────────────────────────────────
# Populated at runtime from config-meta.yaml via scripts/alfred-roster.sh (the
# single source of truth — audit structural #3), so a vault added with
# `alfred create-vault` is monitored on the next 5-minute run with no edit here.
# If the helper or config-meta.yaml is unreadable we fall back to the hardcoded
# roster below — the watchdog must never die from a roster parse failure.
ROSTER_HELPER="$WORK_DIR/scripts/alfred-roster.sh"
declare -A SERVICES=()
if roster_out="$("$ROSTER_HELPER" watchdog 2>/dev/null)" && [[ -n "$roster_out" ]]; then
    while IFS=$'\t' read -r roster_unit roster_pid_file; do
        [[ -n "$roster_unit" ]] && SERVICES["$roster_unit"]="$roster_pid_file"
    done <<< "$roster_out"
else
    echo "[watchdog] roster helper failed — using hardcoded fallback roster"
    SERVICES=(
        [alfred]="$WORK_DIR/data/alfred.pid"
        [alfred@personal]="$WORK_DIR/data-personal/alfred.pid"
        [alfred@finance]="$WORK_DIR/data-finance/alfred.pid"
        [alfred@neuroscience]="$WORK_DIR/data-neuroscience/alfred.pid"
        [alfred@employment]="$WORK_DIR/data-employment/alfred.pid"
    )
fi
# Not a vault (absent from config-meta.yaml) — always in the watchdog set.
SERVICES[alfred-mcp-http]=""

_clear_stale_pid() {
    local pid_file="$1"
    [[ -z "$pid_file" || ! -f "$pid_file" ]] && return 0
    local pid
    pid=$(cut -d: -f1 < "$pid_file" 2>/dev/null || echo "")
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$pid_file"
        echo "[watchdog] Cleared stale PID file: $pid_file (PID $pid was dead)"
    fi
}

_alert_inbox() {
    local svc="$1"
    local detail="$2"
    local ts
    ts=$(date +%Y-%m-%d-%H%M%S)
    mkdir -p "$INBOX"
    cat > "$INBOX/alfred-watchdog-alert-${ts}.md" << EOF
<!-- alfred:source alfred_watchdog -->
# Alfred Watchdog Alert — ${ts}

Service **${svc}** is down and a restart did not bring it back.
Manual intervention required. The watchdog keeps retrying every 5 minutes and
writes one more note when the service recovers.

\`\`\`
${detail}
\`\`\`
EOF
    echo "[watchdog] Inbox alert written: alfred-watchdog-alert-${ts}.md"
}

_is_alerted() { grep -qxF -- "$1" "$ALERTED_FILE"; }

# Close the unit's incident, if one is open: note the recovery, then forget it.
_note_recovery() {
    local svc="$1"
    _is_alerted "$svc" || return 0
    local ts
    ts=$(date +%Y-%m-%d-%H%M%S)
    mkdir -p "$INBOX"
    cat > "$INBOX/alfred-watchdog-recovered-${svc}-${ts}.md" << EOF
<!-- alfred:source alfred_watchdog -->
# Alfred Watchdog Recovery — ${ts}

Service **${svc}** is active again. No action needed.
EOF
    grep -vxF -- "$svc" "$ALERTED_FILE" > "$ALERTED_FILE.tmp" || true
    mv "$ALERTED_FILE.tmp" "$ALERTED_FILE"
    echo "[watchdog] ${svc}: recovered — recovery note written"
}

HEALED=0
FAILED=0

for svc in "${!SERVICES[@]}"; do
    pid_file="${SERVICES[$svc]}"
    status=$(systemctl --user is-active "${svc}.service" 2>/dev/null || echo "unknown")

    if [[ "$status" == "active" ]]; then
        _note_recovery "$svc"
        continue
    fi

    echo "[watchdog] ${svc}: status=${status}"

    # ── Stale PID clear + restart ────────────────────────────────────────────
    echo "[watchdog] ${svc}: stale PID clear + restart"
    _clear_stale_pid "$pid_file"
    systemctl --user reset-failed "${svc}.service" 2>/dev/null || true
    systemctl --user start "${svc}.service" 2>/dev/null || true
    sleep 4

    restart_status=$(systemctl --user is-active "${svc}.service" 2>/dev/null || echo "unknown")
    if [[ "$restart_status" == "active" ]]; then
        echo "[watchdog] ${svc}: healed by restart"
        _note_recovery "$svc"
        HEALED=$((HEALED + 1))
        continue
    fi

    # ── Inbox alert, once per incident ───────────────────────────────────────
    if _is_alerted "$svc"; then
        echo "[watchdog] ${svc}: restart failed — still down, already alerted"
    else
        echo "[watchdog] ${svc}: restart failed — alerting inbox"
        detail=$(systemctl --user status "${svc}.service" --no-pager -n 30 2>&1 || true)
        _alert_inbox "$svc" "$detail"
        echo "$svc" >> "$ALERTED_FILE"
    fi
    FAILED=$((FAILED + 1))
done

echo "[watchdog] Done. Healed=${HEALED} Failed=${FAILED}"
