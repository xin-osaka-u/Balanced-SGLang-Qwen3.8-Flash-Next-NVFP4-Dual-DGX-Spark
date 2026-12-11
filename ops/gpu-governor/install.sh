#!/usr/bin/env bash
# Install or update the governor on THIS node. Needs sudo. Does not (re)start it unless --start is given.
#   sudo ./install.sh master|worker [--start] [--force-env] [--rust BINARY | --python]
# Safe to re-run; keeps an existing /etc/gpu-governor.env unless --force-env.
#   --rust BINARY  also install the Rust port (built elsewhere, see README "Rust port") and switch the unit to it
#   --python       switch the unit back to gpu_governor.py (removes the drop-in)
# Without --rust/--python the current choice is kept. Restart the service to apply a switch.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NODE=${1:?usage: install.sh master|worker [--start] [--force-env] [--rust BINARY | --python]}; shift
START=0; FORCE=0; RUST_BIN=""; PYTHON=0
while [ $# -gt 0 ]; do
  case $1 in
    --start) START=1;;
    --force-env) FORCE=1;;
    --rust) RUST_BIN=${2:?--rust needs the path of the aarch64 binary}; shift;;
    --python) PYTHON=1;;
    *) echo "unknown option $1"; exit 1;;
  esac
  shift
done
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
install -d -m 755 /opt/gpu-governor /var/log/gpu-governor
install -m 755 "$HERE/gpu_governor.py" /opt/gpu-governor/gpu_governor.py
install -m 644 "$HERE/gpu-governor.service" /etc/systemd/system/gpu-governor.service
DROPIN=/etc/systemd/system/gpu-governor.service.d/rust.conf
if [ -n "$RUST_BIN" ]; then
  "$RUST_BIN" --version >/dev/null || { echo "$RUST_BIN does not run on this node"; exit 1; }
  # A static (musl) build runs but cannot dlopen NVML, and would silently fall back to nvidia-smi.
  if ldd "$RUST_BIN" 2>&1 | grep -q "not a dynamic executable"; then
    echo "$RUST_BIN is static; build it for aarch64-unknown-linux-gnu so it can load NVML"; exit 1
  fi
  install -m 755 "$RUST_BIN" /opt/gpu-governor/gpu-governor
  install -d -m 755 "$(dirname "$DROPIN")"
  install -m 644 "$HERE/gpu-governor.rust.conf" "$DROPIN"
  echo "installed $(/opt/gpu-governor/gpu-governor --version); unit now runs the Rust port"
elif [ $PYTHON = 1 ]; then
  rm -f "$DROPIN"
  echo "unit now runs gpu_governor.py"
fi
if [ ! -f /etc/gpu-governor.env ] || [ $FORCE = 1 ]; then
  install -m 600 "$HERE/gpu-governor.env.$NODE" /etc/gpu-governor.env
  echo "wrote /etc/gpu-governor.env from gpu-governor.env.$NODE (edit GOV_TOKEN, GOV_DRY_RUN)"
else
  echo "kept existing /etc/gpu-governor.env"
fi
systemctl daemon-reload
echo "installed. dry run: $(grep ^GOV_DRY_RUN /etc/gpu-governor.env)"
echo "unit configured to run: $(systemctl show -p ExecStart --value gpu-governor | grep -oE 'path=[^ ;]+' | head -1) (takes effect at the next restart)"
if [ $START = 1 ]; then systemctl enable gpu-governor; systemctl restart gpu-governor; sleep 3; systemctl --no-pager status gpu-governor | head -12; fi
echo "status: curl -s http://$(grep ^GOV_LISTEN /etc/gpu-governor.env | cut -d= -f2)/status | python3 -m json.tool"
