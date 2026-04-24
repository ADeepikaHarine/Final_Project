#!/usr/bin/env bash
# ====================================================================
#  uninstall.sh — Edge Security Analytics System Teardown
#  Small City Edge Security Analytics (macOS Native)
# ====================================================================
set -euo pipefail

PLIST_DEST_ROOT="/Library/LaunchDaemons"
PF_CONF="/etc/pf.conf"
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info() { echo -e "${GREEN}[uninstall]${NC} $*"; }
warn() { echo -e "${YELLOW}[uninstall]${NC} $*"; }

if [[ $EUID -ne 0 ]]; then
    echo "uninstall.sh must be run as root: sudo bash scripts/uninstall.sh"
    exit 1
fi

info "=== Edge Security Analytics — Uninstall ==="

# ── Unload and remove launchd agents ─────────────────────────────────
PLISTS=(
    "com.edgesecurity.sentry.plist"
    "com.edgesecurity.analyst.plist"
    "com.edgesecurity.shield.plist"
    "com.edgesecurity.dashboard.plist"
)

for plist in "${PLISTS[@]}"; do
    dest="$PLIST_DEST_ROOT/$plist"
    if [[ -f "$dest" ]]; then
        launchctl unload "$dest" 2>/dev/null || true
        rm -f "$dest"
        info "  Removed $plist"
    fi
done

# ── Flush pfctl blacklist ─────────────────────────────────────────────
info "Clearing pfctl edgesecurity_blacklist…"
pfctl -t edgesecurity_blacklist -T flush 2>/dev/null || true

# ── Restore pf.conf ───────────────────────────────────────────────────
if [[ -f "${PF_CONF}.backup_edgesecurity" ]]; then
    cp "${PF_CONF}.backup_edgesecurity" "$PF_CONF"
    pfctl -f "$PF_CONF" 2>/dev/null || true
    info "  pf.conf restored from backup"
else
    # Remove anchor lines manually if no backup
    sed -i.bak '/edgesecurity/d' "$PF_CONF"
    pfctl -f "$PF_CONF" 2>/dev/null || true
    warn "  Removed edgesecurity lines from pf.conf (no backup found)"
fi

# ── Remove anchor file ────────────────────────────────────────────────
rm -f /etc/pf.anchors/edgesecurity
info "  Removed pfctl anchor file"

# ── Clean up logs ─────────────────────────────────────────────────────
rm -f /tmp/edgesecurity-*.log
info "  Removed log files"

info "=== Uninstall Complete ==="
