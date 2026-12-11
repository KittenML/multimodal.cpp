#!/usr/bin/env bash
# abidiff gate for the public C ABI: compares two builds of
# libmultimodal.so (it exports only the multimodal.h functions; everything else is hidden). Build both with the `abi`
# preset (RelWithDebInfo: abidiff needs the DWARF types), e.g. the merge base and the candidate:
#   tools/abi_check.sh <old>/build/abi/lib/libmultimodal.so <new>/build/abi/lib/libmultimodal.so
# Inserting a field into mm_tts_params makes abidiff fail (exit 1, "1 data member
# insertion", 19 offset changes); the same library against itself passes. Do not add --header-file1/2: with them
# abidiff filtered that very change out.
# Exit 0: identical ABI or only added functions; 1: a change that needs an RFC (and, if incompatible, an ABI bump).
set -euo pipefail
OLD=$1
NEW=$2
set +e
abidiff --no-added-syms "$OLD" "$NEW"
rc=$?
set -e
# abidiff exit status bits: 1 error, 2 usage error, 4 ABI change, 8 incompatible ABI change.
if (( rc & 3 )); then echo "abi_check: abidiff error (status $rc)"; exit 1; fi
if (( rc & 8 )); then echo "abi_check: INCOMPATIBLE ABI change: needs an RFC and a MM_ABI_VERSION bump"; exit 1; fi
if (( rc & 4 )); then echo "abi_check: ABI change (struct append, enum value): needs an accepted RFC and new layout pins"; exit 1; fi
echo "abi_check: OK (no change to the existing ABI)"
