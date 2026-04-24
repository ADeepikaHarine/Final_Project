#!/usr/bin/env bash
# ====================================================================
#  install.sh — Edge Security Analytics System Setup
#  Small City Edge Security Analytics (macOS Native)
# ====================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LAUNCHD_DIR="$PROJECT_DIR/launchd"
PLIST_DEST_ROOT="/Library/LaunchDaemons"
PF_ANCHOR_SRC="$PROJECT_DIR/shield/pf_anchor.conf"
PF_ANCHOR_DEST="/etc/pf.anchors/edgesecurity"
PF_CONF="/etc/pf.conf"
SHARED_DIR="$PROJECT_DIR/shared"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()    { echo -e "${GREEN}[install]${NC} $*"; }
warn()    { echo -e "${YELLOW}[install]${NC} $*"; }
error()   { echo -e "${RED}[install]${NC} $*" >&2; }

# ── Require root ──────────────────────────────────────────────────────
if [[ $EUID -ne 0 ]]; then
    error "install.sh must be run as root: sudo bash scripts/install.sh"
    exit 1
fi

info "=== Small City Edge Security Analytics — Install ==="
info "Project directory: $PROJECT_DIR"

# ── Create shared state directory ─────────────────────────────────────
info "Creating shared state directory…"
mkdir -p "$SHARED_DIR"
echo "[]" > "$SHARED_DIR/alerts.json"
echo "[]" > "$SHARED_DIR/anomalies.json"
echo "{}" > "$SHARED_DIR/block_log.json"
chmod 777 "$SHARED_DIR"
chmod 666 "$SHARED_DIR"/*.json

# ── Install Python dependencies ────────────────────────────────────────
info "Installing Python dependencies…"

PYTHON=$(command -v python3 || /usr/bin/python3)
"$PYTHON" -m pip install --quiet --upgrade pip

info "  → sentry (scapy, psutil)"
"$PYTHON" -m pip install --quiet -r "$PROJECT_DIR/sentry/requirements.txt"

info "  → analyst (numpy, tensorflow-macos or tflite-runtime)"
"$PYTHON" -m pip install --quiet numpy scipy || true
# Try tensorflow-macos first (Apple Silicon / Intel native)
"$PYTHON" -m pip install --quiet tensorflow-macos 2>/dev/null || \
    "$PYTHON" -m pip install --quiet tensorflow 2>/dev/null || \
    warn "TensorFlow not installed — Analyst will use Z-score fallback mode."

info "  → dashboard (streamlit, pandas, plotly)"
"$PYTHON" -m pip install --quiet -r "$PROJECT_DIR/dashboard/requirements.txt"

# ── Train TFLite Model (optional) ─────────────────────────────────────
info "Training synthetic TFLite model (if TensorFlow available)…"
"$PYTHON" "$PROJECT_DIR/analyst/train_model.py" || \
    warn "Model training skipped — Analyst will use statistical fallback."

# ── Set up pfctl Anchor ───────────────────────────────────────────────
info "Setting up pf firewall anchor…"

# Backup pf.conf
if [[ -f "$PF_CONF" && ! -f "${PF_CONF}.backup_edgesecurity" ]]; then
    cp "$PF_CONF" "${PF_CONF}.backup_edgesecurity"
    info "  pf.conf backed up to ${PF_CONF}.backup_edgesecurity"
fi

# Install anchor file
cp "$PF_ANCHOR_SRC" "$PF_ANCHOR_DEST"
chmod 644 "$PF_ANCHOR_DEST"
info "  Anchor installed at $PF_ANCHOR_DEST"

# Add anchor include to pf.conf if not already present
ANCHOR_LINE='anchor "edgesecurity"'
LOAD_LINE='load anchor "edgesecurity" from "/etc/pf.anchors/edgesecurity"'

if ! grep -q "edgesecurity" "$PF_CONF"; then
    echo "" >> "$PF_CONF"
    echo "# Edge Security Analytics" >> "$PF_CONF"
    echo "$ANCHOR_LINE" >> "$PF_CONF"
    echo "$LOAD_LINE" >> "$PF_CONF"
    info "  Added edgesecurity anchor to $PF_CONF"
else
    info "  edgesecurity anchor already in $PF_CONF"
fi

# Reload pf
pfctl -f "$PF_CONF" 2>/dev/null || warn "pfctl reload had warnings (may be OK)"
pfctl -e 2>/dev/null || true
info "  pf firewall reloaded"

# ── Install and Load launchd Agents ───────────────────────────────────
info "Installing launchd agents to $PLIST_DEST_ROOT …"

PLISTS=(
    "com.edgesecurity.sentry.plist"
    "com.edgesecurity.analyst.plist"
    "com.edgesecurity.shield.plist"
    "com.edgesecurity.dashboard.plist"
)

for plist in "${PLISTS[@]}"; do
    src="$LAUNCHD_DIR/$plist"
    dest="$PLIST_DEST_ROOT/$plist"
    label="${plist%.plist}"

    # Unload if already loaded
    launchctl unload "$dest" 2>/dev/null || true

    cp "$src" "$dest"
    chown root:wheel "$dest"
    chmod 644 "$dest"

    launchctl load "$dest"
    info "  ✅ Loaded $label"
done

# ── Verify ────────────────────────────────────────────────────────────
echo ""
info "=== Verification ==="
sleep 2
echo ""
echo "launchd agents:"
launchctl list | grep edgesecurity || warn "No edgesecurity agents found in launchctl list"

echo ""
echo "pfctl table:"
pfctl -t edgesecurity_blacklist -T show 2>/dev/null && echo "(empty — no blocks yet)" || warn "Table not yet available"

echo ""
info "=== Installation Complete ==="
info "Dashboard available at: http://localhost:8080"
info "Logs:  tail -f /tmp/edgesecurity-*.log"
info "Uninstall: sudo bash $PROJECT_DIR/scripts/uninstall.sh"
