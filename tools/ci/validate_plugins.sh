#!/usr/bin/env bash
# usage: validate_plugins.sh <dist directory>: runs the plugin validators that exist for this
# platform (docs/05 section 1). Downloads are pinned by SHA-256.
set -euo pipefail
# One virtual display for every validator
if [ "$(uname -s)" = Linux ] && [ -z "${DISPLAY:-}" ]; then
  exec xvfb-run -a "$0" "$@"
fi
dist=$(cd "$1" && pwd)
work=$(mktemp -d)
cd "$work"

fetch() { # url sha256 file
  curl --fail --silent --show-error --location --retry 3 --output "$3" "$1"
  if command -v sha256sum >/dev/null; then
    echo "$2 *$3" | sha256sum --check -
  else
    echo "$2 *$3" | shasum --algorithm 256 --check -
  fi
}
pluginval_url=https://github.com/Tracktion/pluginval/releases/download/v1.0.4
clap_url=https://github.com/free-audio/clap-validator/releases/download/0.4.1/clap-validator-0.4.1-127-g152b982

case "$(uname -s)" in
Linux)
  fetch $pluginval_url/pluginval_Linux.zip c01c49d8063965c4c2dea8324468336768f5c9139e0b1caebde14c2400b55352 pluginval.zip
  fetch $clap_url-ubuntu-22.04.zip 49edadcfb407ea0dd946ce418300e853fbd2660fa4b0d00e4f19ff8eef24ad90 clap.zip
  unzip -q pluginval.zip && unzip -q clap.zip && tar -xzf clap-validator-*.tar.gz
  pluginval=(./pluginval)
  clap_validator=("$(find . -type f -name clap-validator)")
  ;;
Darwin)
  fetch $pluginval_url/pluginval_macOS.zip 3c4c533bda0c5059eea3ddaea752d757ee2025041f0f47e6bcb0e87f6082b29f pluginval.zip
  unzip -q pluginval.zip
  pluginval=(./pluginval.app/Contents/MacOS/pluginval)
  ;;
*)
  fetch $pluginval_url/pluginval_Windows.zip c08e61ce3b96db41636f8ec7e76f4c7e2c13ebdac7fa1b5a1f52b4f32ec715ab pluginval.zip
  # Git Bash has no unzip, but the tar of Windows reads zip files
  "$(cygpath "$SYSTEMROOT")/System32/tar.exe" -xf pluginval.zip
  pluginval=(./pluginval.exe)
  dist=$(cygpath --mixed "$dist")
  ;;
esac

# Side by side; each log is printed whole afterwards
plugins=("AURA Live.vst3" "AURA ARA Skeleton.vst3")
pids=()
# On Linux a crash leaves a core file, whose threads are printed below.
if [ "$(uname -s)" = Linux ] && sudo -n true 2>/dev/null; then
  command -v gdb >/dev/null || sudo apt-get install -y -qq gdb >/dev/null 2>&1 || true
  sudo sysctl -q -w kernel.core_pattern="$work/core.%p" || true
  ulimit -c unlimited || true
fi
for index in "${!plugins[@]}"; do
  "${pluginval[@]}" --strictness-level 10 --validate "$dist/${plugins[$index]}" \
    >"pluginval-$index.log" 2>&1 &
  pids+=($!)
done
failed=0
for index in "${!plugins[@]}"; do
  status=0
  wait "${pids[$index]}" || status=$?
  echo "::group::pluginval: ${plugins[$index]} (exit code $status)"
  cat "pluginval-$index.log"
  echo "::endgroup::"
  [ "$status" = 0 ] || failed=1
done
for core in core.*; do
  if [ -f "$core" ] && command -v gdb >/dev/null; then
    echo "::group::gdb: $core"
    gdb -batch -ex "thread apply all bt" "${pluginval[0]}" "$core" 2>&1 | tail -n 200 || true
    echo "::endgroup::"
  fi
done
[ "$failed" = 0 ] || exit 1

if [ -n "${clap_validator+x}" ]; then
  echo "::group::clap-validator"
  "${clap_validator[@]}" validate "$dist/AURA Live.clap"
  echo "::endgroup::"
fi

if [ "$(uname -s)" = Darwin ]; then
  components="$HOME/Library/Audio/Plug-Ins/Components"
  mkdir -p "$components"
  cp -R "$dist/AURA Live.component" "$components/"
  killall -9 AudioComponentRegistrar 2>/dev/null || true
  echo "::group::auval"
  auval -v aumf Aulv Aura
  echo "::endgroup::"
fi
