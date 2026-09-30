#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/cmake-build-debug"
BINARY="$BUILD_DIR/nnsd_client"

if [[ ! -x "$BINARY" ]]; then
    echo "nnsd_client binary not found. Building..."
    CMAKE=/snap/clion/493/bin/cmake/linux/x64/bin/cmake
    NINJA=/snap/clion/493/bin/ninja/linux/x64/ninja
    "$CMAKE" -S "$SCRIPT_DIR" -B "$BUILD_DIR" -G Ninja \
             -DCMAKE_BUILD_TYPE=Debug \
             -DCMAKE_MAKE_PROGRAM="$NINJA"
    "$CMAKE" --build "$BUILD_DIR" --target nnsd_client -j"$(nproc)"
fi

# ── Environment variable overrides ───────────────────────────────────────────
# Any of these can be set before calling this script, or exported in the shell.
# They take precedence over nnsd_client.conf.
#
#   NNSD_SERVER_HOSTS   comma-separated list of nnsd server hosts
#   NNSD_SERVER_PORT    nnsd TCP port (default 2122)
#   NNSD_HTTP_PORT      HTTP / dashboard port (default 8080)
#   NNSD_MOUNT_POINT    nnsd data root (default /opt/neural/data)
#   NNSD_LISTEN_PORT    async callback listener port (default 0 = OS-assigned)
#   NNSD_UI_ENABLED     set to false to disable the built-in dashboard
#   NNSD_REDIS_HOST     Redis host (default 127.0.0.1)
#   NNSD_REDIS_PORT     Redis port (default 6379)

echo "Starting nnsd_client (foreground)"
echo "  Binary     : $BINARY"
echo "  Config     : $BUILD_DIR/nnsd_client.conf"
echo "  Server(s)  : ${NNSD_SERVER_HOSTS:-(from config)}"
echo "  HTTP port  : ${NNSD_HTTP_PORT:-8080}"
echo "  Mount point: ${NNSD_MOUNT_POINT:-(from config)}"
echo ""

exec "$BINARY"
