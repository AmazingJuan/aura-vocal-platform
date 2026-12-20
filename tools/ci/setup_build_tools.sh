#!/usr/bin/env bash
# Prepares a GitHub runner for fast builds: installs ccache, pinned by SHA-256, and on Windows puts
# the MSVC environment into GITHUB_ENV, because Ninja does not look for the compiler itself.
set -euo pipefail
version=4.14.4
tools="$RUNNER_TEMP/ccache-$version"
mkdir -p "$tools"
cd "$tools"

case "$(uname -s)" in
Linux)
  asset=ccache-$version-linux-x86_64-glibc.tar.gz
  hash=239cfd2344a3de92629c7a517fea55f6d81f72bfcfae16075e6415628a57202a
  ;;
Darwin)
  asset=ccache-$version-darwin.tar.gz
  hash=de1429cbcd37d761c5b01153aa99f6f7df7b9a6796d0bd6661bea72782954c72
  ;;
*)
  asset=ccache-$version-windows-x86_64.zip
  hash=e3084bd3660319dd27d561edb95e33a926b11ca1617985ea50ed8a2ec24fe80e
  ;;
esac

curl --fail --silent --show-error --location --retry 3 --output "$asset" \
  "https://github.com/ccache/ccache/releases/download/v$version/$asset"
if command -v sha256sum >/dev/null; then
  echo "$hash *$asset" | sha256sum --check -
else
  echo "$hash *$asset" | shasum --algorithm 256 --check -
fi
case "$asset" in
# Git Bash has no unzip, but the tar of Windows reads zip files
*.zip) "$(cygpath "$SYSTEMROOT")/System32/tar.exe" -xf "$asset" ;;
*) tar -xzf "$asset" ;;
esac
binary=$(find "$tools" -type f \( -name ccache -o -name ccache.exe \) | head -n 1)
"$binary" --version | head -n 1
bin=$(dirname "$binary")

case "$(uname -s)" in
Linux | Darwin) ;;
*)
  bin=$(cygpath --windows "$bin")
  vswhere="$(cygpath "$PROGRAMFILES (x86)")/Microsoft Visual Studio/Installer/vswhere.exe"
  visual_studio=$("$vswhere" -latest -products '*' -property installationPath \
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 | tr -d '\r')
  printf '@call "%s\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul || exit /b 1\r\n@set\r\n' \
    "$visual_studio" >vcvars.bat
  MSYS2_ARG_CONV_EXCL='*' cmd.exe /d /c '.\vcvars.bat' | tr -d '\r' >environment.txt
  grep -iE '^(INCLUDE|LIB|LIBPATH|VCToolsInstallDir|VCINSTALLDIR|WindowsSdkDir|WindowsSDKVersion|UCRTVersion|UniversalCRTSdkDir)=' \
    environment.txt >>"$GITHUB_ENV"
  # Later entries of GITHUB_PATH come first, so the order of PATH is reversed
  grep -i '^PATH=' environment.txt | cut -d= -f2- | tr ';' '\n' | grep -iE 'Visual Studio|Windows Kits' |
    tac >>"$GITHUB_PATH"
  ;;
esac
echo "$bin" >>"$GITHUB_PATH"
