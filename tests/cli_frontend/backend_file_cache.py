"""Offline CLI cache lifecycle with pinned tiny fixture bytes and no model/network requests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RELEASE = json.loads((ROOT / 'tools/gguf-release.json').read_text())
CPU = 'layout-version.txt'
CUDA = 'VieNeu-TTS-v3-Turbo-GGUF/LICENSE'
SHARED = 'Z-Image-Turbo-GGUF/LICENSE.md'
PAYLOAD = b'Multimodal.cpp weights layout 2: one folder per model.\n'
LICENSE = (ROOT / 'models/kitten_tts/kt2n/licenses/Apache-2.0.txt').read_bytes()


def main(executable):
    for name, contents in ((CPU, PAYLOAD), (CUDA, LICENSE), (SHARED, LICENSE)):
        assert hashlib.sha256(contents).hexdigest() == RELEASE['sha256'][name]
    with tempfile.TemporaryDirectory(prefix='mm-backend-files-') as temp:
        root = Path(temp); catalog = root / 'catalog'; catalog.mkdir()
        manifest = json.loads((ROOT / 'tests/cli_frontend/catalog/qwen3-tts-custom.json').read_text())
        manifest.update(id='sano-fixture', aliases=['sano-amy-fixture'])
        precision = manifest['precisions']['q8_0']
        precision.update(backends=['cpu', 'cuda', 'rocm'], default_on=['cpu', 'cuda', 'rocm'],
                         files=[CPU, CUDA, SHARED], memory_gb=0.1,
                         backend_file_sets={'cpu-family': {'backends':['cpu', 'rocm'], 'files':[CPU, SHARED]},
                                            'cuda': {'backends':['cuda'], 'files':[CUDA, SHARED]}})
        (catalog / 'sano-fixture.json').write_text(json.dumps(manifest))
        home = root / 'home'; files = home / 'models' / RELEASE['repository'] / RELEASE['revision']
        for name, contents in ((CPU, PAYLOAD), (SHARED, LICENSE)):
            target = files / name; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(contents)
        refs = files / '.refs'; refs.mkdir(parents=True, exist_ok=True)
        old = refs / 'sano-fixture--q8_0.json'
        other = refs / 'other--q8_0.json'; other.write_text(json.dumps([SHARED]))
        env = {**os.environ, 'MULTIMODAL_HOME':str(home), 'MULTIMODAL_CATALOG_DIR':str(catalog),
               'MULTIMODAL_RUNNER_DIR':str(root / 'no-runners'), 'MULTIMODAL_MCP_CALL':'1',
               'MULTIMODAL_SYSTEM_ROOT':str(root), 'HF_ENDPOINT':'http://127.0.0.1:9', 'HF_TOKEN':''}
        def call(*args, code=0):
            # The offline MCP child treats stdin EOF as a cancellation. Keep its caller pipe open until exit.
            reader, writer = os.pipe()
            try:
                result = subprocess.run([executable, *args], stdin=reader, env=env, capture_output=True, text=True, timeout=20)
            finally:
                os.close(reader)
                os.close(writer)
            assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
            return result
        call('pull', 'sano-amy-fixture:q8_0', '--device', 'cpu')
        selected = refs / 'sano-fixture--q8_0.backend-cpu-family.json'
        assert set(json.loads(selected.read_text())) == {CPU, SHARED}
        assert not (files / CUDA).exists()
        run = call('run', 'sano-amy-fixture:q8_0', 'hello', '--device', 'cpu', code=4)
        assert 'runner' in run.stderr.lower() and 'incomplete' not in run.stderr.lower(), run.stderr
        target = files / CUDA; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(LICENSE)
        old.write_text(json.dumps([CPU, CUDA, SHARED]))
        call('pull', 'sano-amy-fixture:q8_0', '--device', 'cpu')
        assert set(json.loads(old.read_text())) == {CPU, CUDA, SHARED}
        assert (files / CUDA).read_bytes() == LICENSE
        # A second backend's separate old-style synthetic claim must be visited once on base deletion.
        cuda_record = refs / 'sano-fixture--q8_0.backend-cuda.json'
        cuda_record.write_text(json.dumps([CUDA, SHARED]))
        call('rm', 'sano-amy-fixture:q8_0', '--device', 'cpu')
        assert not selected.exists() and not cuda_record.exists() and not old.exists()
        assert not (files / CPU).exists() and not (files / CUDA).exists()
        assert (files / SHARED).read_bytes() == LICENSE and other.exists()

        # Old releases wrote a combined reference and verification stamps. A run may reuse that record
        # without creating any new per-backend lock or reference; explicit pulls still claim their set.
        sets = precision.pop('backend_file_sets')
        for scenario in ('legacy-run', 'other-variant-record', 'explicit-pull'):
            env['MULTIMODAL_HOME'] = str(root / scenario)
            legacy_files = Path(env['MULTIMODAL_HOME']) / 'models' / RELEASE['repository'] / RELEASE['revision']
            for name, contents in ((CPU, PAYLOAD), (CUDA, LICENSE), (SHARED, LICENSE)):
                target = legacy_files / name; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(contents)
            (catalog / 'sano-fixture.json').write_text(json.dumps(manifest))
            call('pull', 'sano-amy-fixture:q8_0', '--device', 'cpu')  # old combined record and stamps
            legacy_refs = legacy_files / '.refs'
            legacy_marker = legacy_refs / 'sano-fixture--q8_0.json'
            assert set(json.loads(legacy_marker.read_text())) == {CPU, CUDA, SHARED}
            if scenario == 'other-variant-record':
                legacy_marker.write_text(json.dumps([CUDA, SHARED]) + '\n')
            precision['backend_file_sets'] = sets
            (catalog / 'sano-fixture.json').write_text(json.dumps(manifest))
            before = {path.name for path in legacy_refs.iterdir()}
            variant = legacy_refs / 'sano-fixture--q8_0.backend-cpu-family.json'
            variant_lock = legacy_refs / 'sano-fixture--q8_0.backend-cpu-family.lock'
            if scenario == 'explicit-pull':
                call('pull', 'sano-amy-fixture:q8_0', '--device', 'cpu')
                assert variant.exists(), 'explicit pull must still record its own claim'
            else:
                run = call('run', 'sano-amy-fixture:q8_0', 'hello', '--device', 'cpu', code=4)
                assert 'runner' in run.stderr.lower() and 'incomplete' not in run.stderr.lower(), run.stderr
                if scenario == 'legacy-run':
                    assert {path.name for path in legacy_refs.iterdir()} == before
                    assert not variant.exists() and not variant_lock.exists(), 'legacy run wrote a new claim'
                else:
                    assert variant.exists(), 'a different variant record must not satisfy CPU readiness'
            precision.pop('backend_file_sets')
    print('PASS selected cache claims, legacy reuse and shared-file deletion')


if __name__ == '__main__': main(sys.argv[1])
