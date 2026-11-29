#!/usr/bin/env bash
set -euo pipefail

# Local Ollama installer/updater (no root required).
#
# Usage:
#   ./scripts/install_update_ollama_local.sh [auto|install|update|reinstall] [install_dir]
#
# Examples:
#   ./scripts/install_update_ollama_local.sh
#   ./scripts/install_update_ollama_local.sh update "${HOME}/ollama"
#
# Environment override:
#   OLLAMA_INSTALL_DIR=/custom/path ./scripts/install_update_ollama_local.sh auto

MODE="${1:-auto}"

DEFAULT_DIR="${HOME}/ollama"

INSTALL_DIR="${2:-${OLLAMA_INSTALL_DIR:-$DEFAULT_DIR}}"
BIN_PATH="${INSTALL_DIR}/bin/ollama"

get_ollama_version() {
  local raw parsed
  raw="$(${BIN_PATH} -v 2>&1 || ${BIN_PATH} --version 2>&1 || true)"
  parsed="$(echo "${raw}" | sed -n 's/.*version is[[:space:]]*//p' | head -n 1)"
  if [[ -n "${parsed}" ]]; then
    echo "${parsed}"
  else
    echo "${raw}" | head -n 1
  fi
}

case "${MODE}" in
  auto|install|update|reinstall) ;;
  *)
    echo "Error: invalid mode '${MODE}'"
    echo "Valid modes: auto, install, update, reinstall"
    exit 1
    ;;
esac

if [[ "${MODE}" == "auto" ]]; then
  if [[ -x "${BIN_PATH}" ]]; then
    MODE="update"
  else
    MODE="install"
  fi
fi

if [[ "${MODE}" == "install" && -x "${BIN_PATH}" ]]; then
  echo "Error: Ollama already exists at ${BIN_PATH}. Use update or reinstall."
  exit 1
fi

if [[ "${MODE}" == "update" && ! -x "${BIN_PATH}" ]]; then
  echo "Error: no existing Ollama binary at ${BIN_PATH}. Use install or auto."
  exit 1
fi

ARCH_RAW="$(uname -m)"
case "${ARCH_RAW}" in
  x86_64|amd64) ARCH="amd64" ;;
  aarch64|arm64) ARCH="arm64" ;;
  *)
    echo "Error: unsupported architecture '${ARCH_RAW}'."
    echo "Supported architectures: x86_64/amd64, aarch64/arm64"
    exit 1
    ;;
esac

URL="https://github.com/ollama/ollama/releases/latest/download/ollama-linux-${ARCH}.tar.zst"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

mkdir -p "${INSTALL_DIR}"

echo "Mode: ${MODE}"
echo "Install dir: ${INSTALL_DIR}"
echo "Download URL: ${URL}"

if [[ -x "${BIN_PATH}" ]]; then
  BEFORE_VERSION="$(get_ollama_version)"
  echo "Current version: ${BEFORE_VERSION:-unknown}"
fi

echo "Downloading Ollama..."
curl -fL "${URL}" -o "${TMP_DIR}/ollama.tar.zst"

if [[ "${MODE}" == "update" || "${MODE}" == "reinstall" ]]; then
  if [[ -x "${BIN_PATH}" ]]; then
    BACKUP_PATH="${BIN_PATH}.bak.$(date +%Y%m%d_%H%M%S)"
    cp -a "${BIN_PATH}" "${BACKUP_PATH}"
    echo "Backup created: ${BACKUP_PATH}"
  fi
fi

echo "Extracting into ${INSTALL_DIR}..."
if tar --help 2>/dev/null | grep -q -- '--zstd'; then
  tar --zstd -xf "${TMP_DIR}/ollama.tar.zst" -C "${INSTALL_DIR}"
elif command -v unzstd >/dev/null 2>&1; then
  unzstd -c "${TMP_DIR}/ollama.tar.zst" | tar -xf - -C "${INSTALL_DIR}"
elif command -v zstd >/dev/null 2>&1; then
  zstd -dc "${TMP_DIR}/ollama.tar.zst" | tar -xf - -C "${INSTALL_DIR}"
else
  echo "Error: cannot extract .tar.zst. Install tar with zstd support or zstd package."
  exit 1
fi

if [[ ! -x "${BIN_PATH}" ]]; then
  chmod +x "${BIN_PATH}" || true
fi

if [[ ! -x "${BIN_PATH}" ]]; then
  echo "Error: install appears incomplete; ${BIN_PATH} is missing or not executable."
  exit 1
fi

AFTER_VERSION="$(get_ollama_version)"
echo "Installed version: ${AFTER_VERSION:-unknown}"

echo "Done."
echo "Run with: ${BIN_PATH}"
