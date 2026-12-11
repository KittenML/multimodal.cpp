#!/usr/bin/env bash
# Fetch SEA-G2P 0.9.1 (Apache-2.0, the exact version the vendor pins) and make its Rust core a plain rlib:
# the PyO3 binding layer is removed (no Python in the serving path); the normalizer and G2P code are untouched.
# usage: prepare_sea_g2p.sh OUT_DIR   -> OUT_DIR/sea_g2p-0.9.1 (crate "sea-g2p-rs"), OUT_DIR/sea_g2p.bin
set -euo pipefail
out=${1:?OUT_DIR}
url=https://files.pythonhosted.org/packages/source/s/sea_g2p/sea_g2p-0.9.1.tar.gz
sha=9ecb286442c34c96b8a2f20bf32196c168271600a8bad1cf23825d0e1b8fb3da
mkdir -p "$out"; cd "$out"
if [[ ! -f sea_g2p-0.9.1.tar.gz ]] || ! echo "$sha  sea_g2p-0.9.1.tar.gz" | sha256sum -c --status; then
  curl -fsSL -o sea_g2p-0.9.1.tar.gz "$url"
fi
echo "$sha  sea_g2p-0.9.1.tar.gz" | sha256sum -c --status || { echo "sea_g2p sdist sha256 mismatch" >&2; exit 1; }
rm -rf sea_g2p-0.9.1 && tar xzf sea_g2p-0.9.1.tar.gz
cd sea_g2p-0.9.1
cp python/sea_g2p/sea_g2p.bin "$out/sea_g2p.bin"
"${PYTHON:-python3}" - <<'PY'
import re, pathlib
c = pathlib.Path('Cargo.toml'); t = c.read_text(encoding='utf-8')
t = t.replace('crate-type = ["cdylib", "rlib"]', 'crate-type = ["rlib"]')
t = re.sub(r'^pyo3 = .*\n', '', t, flags=re.M)
t = re.sub(r'\[build-dependencies\]\n(?:[^\[\n].*\n)*', '', t)
c.write_text(t, encoding='utf-8')
lib = pathlib.Path('src/lib.rs')
lib.write_text('//! sea-g2p 0.9.1 Rust core without the PyO3 binding layer (patched by Multimodal.cpp prepare_sea_g2p.sh).\n'
               'pub mod core;\npub mod g2p;\npub mod lang;\npub mod punc;\n', encoding='utf-8')
vi = pathlib.Path('src/lang/vi/mod.rs'); t = vi.read_text(encoding='utf-8')
t = t.replace('use pyo3::prelude::*;\n', '')
for pat in [r'^\s*#\[pyclass\]\n', r'^\s*#\[pyo3\(get\)\]\n', r'^\s*#\[pymethods\]\n', r'^\s*#\[new\]\n',
            r'^\s*#\[pyo3\(signature = [^\n]*\)\]\n']:
    t = re.sub(pat, '', t, flags=re.M)
t = t.replace('pub fn normalize_batch(&self, py: Python<\'_>, texts: Vec<String>, punc_norm: bool) -> PyResult<Vec<String>> {\n        py.allow_threads(|| {\n            use rayon::prelude::*;\n            Ok(texts.into_par_iter().map(|t| self.normalize(&t, punc_norm)).collect())\n        })\n    }',
              'pub fn normalize_batch(&self, texts: Vec<String>, punc_norm: bool) -> Vec<String> {\n        texts.iter().map(|t| self.normalize(t, punc_norm)).collect()\n    }')
assert 'pyo3' not in t and 'Python<' not in t, 'pyo3 left in vi/mod.rs'
vi.write_text(t, encoding='utf-8')
import subprocess
left = subprocess.run(['grep', '-rln', 'pyo3', 'src'], capture_output=True, text=True).stdout.strip()
assert not left, left
PY
rm -f build.rs
echo "prepared $out/sea_g2p-0.9.1 (no pyo3) and $out/sea_g2p.bin"
