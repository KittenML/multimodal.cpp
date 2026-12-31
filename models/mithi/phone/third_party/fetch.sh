#!/bin/bash
# fetch.cmake with TP from the environment (default: sources/ next to this script).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec cmake -DTP="${TP:-"$here/sources"}" -P "$here/fetch.cmake"
