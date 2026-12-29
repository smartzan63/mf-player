#!/usr/bin/env bash
# check-16k-apk.sh: fail when a CPU native library in an APK is not 16 KB
# page-size compatible.
#
# Usage: scripts/ci/check-16k-apk.sh <apk>
#   READELF   llvm-readelf to use (default: llvm-readelf on PATH)
#   ZIPALIGN  zipalign with -P support (build-tools 35+); unset skips the zip check
#
# ELF check: every LOAD segment of each AArch64 / x86-64 .so must have an
# alignment that is a multiple of 16384. Other machines (the Hexagon DSP skel
# is loaded by the DSP, not by the Android linker) are listed and skipped.
# Zip check: zipalign -c -P 16 (uncompressed .so entries on 16 KB boundaries).
set -euo pipefail

APK="${1:?usage: check-16k-apk.sh <apk>}"
READELF="${READELF:-llvm-readelf}"
WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT

unzip -q "$APK" 'lib/*' -d "$WORK"
mapfile -t LIBS < <(cd "$WORK" && find lib -name '*.so' | LC_ALL=C sort)
echo "apk: $APK"
echo "native libraries in apk: ${LIBS[*]:-none}"
(( ${#LIBS[@]} > 0 )) || { echo "FAIL: no .so found under lib/ in the apk"; exit 1; }

checked=0 failed=0
for rel in "${LIBS[@]}"; do
  so="$WORK/$rel"
  machine="$("$READELF" -h "$so" | sed -n 's/^ *Machine: *//p')"
  aligns="$("$READELF" -lW "$so" | awk '$1 == "LOAD" { print $NF }' | tr '\n' ' ')"
  case "$machine" in
    AArch64|*X86-64*) ;;
    *) echo "SKIP $rel machine=[$machine] load_align=[$aligns]"; continue ;;
  esac
  checked=$((checked + 1))
  bad=""
  for a in $aligns; do (( a % 16384 == 0 )) || bad="$bad $a"; done
  if [[ -z "$aligns" || -n "$bad" ]]; then
    echo "FAIL $rel machine=[$machine] load_align=[$aligns] misaligned=[${bad# }]"
    failed=$((failed + 1))
  else
    echo "PASS $rel machine=[$machine] load_align=[$aligns]"
  fi
done
echo "elf check: checked=$checked failed=$failed"
(( checked > 0 )) || { echo "FAIL: no CPU .so was checked"; exit 1; }

if [[ -n "${ZIPALIGN:-}" ]]; then
  if "$ZIPALIGN" -c -P 16 -v 4 "$APK" > "$WORK/zipalign.log" 2>&1; then
    echo "zipalign -c -P 16: PASS"
  else
    grep -E '\.so|BAD|fail' "$WORK/zipalign.log" || tail -20 "$WORK/zipalign.log"
    echo "zipalign -c -P 16: FAIL"
    failed=$((failed + 1))
  fi
else
  echo "zipalign -c -P 16: skipped (ZIPALIGN unset)"
fi
(( failed == 0 ))
