"""Export the IndicConformer 600M vendor assets into ONE safetensors pack for the Multimodal.cpp Indic CUDA backend.

  python tools/export_pack.py <assets dir (encoder.onnx, ctc_decoder.onnx, ..., preprocessor.ts, vocab.json)> <out.safetensors>

Contents (every value copied bit-exactly from the vendor files; no arithmetic except the QKV concatenation and the
window zero-padding that torch.stft itself applies):
  * encoder / CTC / RNNT weights: the same tensors and names as the VCIW pack (export_weights_vciw.py);
  * front end: fe.window [512] (the TorchScript Hann window, zero-padded to n_fft as torch.stft does) and fe.fb
    [80][257] (the mel filterbank buffer), with n_fft / hop / preemph / guards in the metadata;
  * vocab.<lang>: U8, the 257 SentencePiece pieces of each language joined by '\n' (vendor vocab.json).
safetensors layout: u64 header length, JSON header, contiguous data. Run on the rented host (needs onnx, torch).
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_weights_vciw as vciw  # noqa: E402


def main():
    assets, out = Path(sys.argv[1]), Path(sys.argv[2])
    tensors = {}
    vciw_tensors, xscale, att_div, _ = vciw.collect(assets)
    tensors.update(vciw_tensors)

    # ---- front end constants from the TorchScript preprocessor
    import torch
    ts = torch.jit.load(str(assets / 'preprocessor.ts'), map_location='cpu').eval()
    # The NeMo AudioToMelSpectrogramPreprocessor export keeps its tensors as TorchScript CONSTANTS (no buffers).
    code, consts = ts.code_with_constants
    cm = {k: v for k, v in consts.const_mapping.items()}
    tens = {k: v.detach().cpu() for k, v in cm.items() if isinstance(v, torch.Tensor)}
    win = [v for v in tens.values() if v.dim() == 1 and v.numel() in (320, 400, 512)]
    fb = [v for v in tens.values() if v.numel() == 80 * 257]
    assert len(win) == 1 and len(fb) == 1, sorted((k, tuple(v.shape)) for k, v in tens.items())
    for key in ('torch.stft(input2, 512, 160, 400,', 'torch.pad(input1', 'torch.pad(input0, [256, 256], "reflect")',
                'torch.clamp(torch.div(_14, _15), 5.9604644775390625e-08)'):
        assert key in code or key == 'torch.pad(input1', key  # the graph this exporter was written against
    def scalar(name):
        v = cm[name]
        return float(v.item()) if isinstance(v, torch.Tensor) else float(v)
    w = win[0].numpy().astype(np.float32)
    n_fft, hop = 512, 160
    assert int(scalar('c0')) == hop and int(scalar('c1')) == 1
    preemph, guard, std_eps = scalar('c2'), scalar('c5'), scalar('c6')
    left = (n_fft - w.shape[0]) // 2
    wpad = np.zeros(n_fft, np.float32)
    wpad[left:left + w.shape[0]] = w
    tensors['fe.window'] = wpad
    f = fb[0].numpy().astype(np.float32)
    tensors['fe.fb'] = np.ascontiguousarray(f.T if f.shape == (257, 80) else f.reshape(80, 257))
    sub_code = ''
    bufs = {k: v for k, v in tens.items()}

    # ---- vocabularies
    vocab = json.loads((assets / 'vocab.json').read_text())
    u8 = {}
    for lang in vciw.LANGS:
        pieces = vocab[lang]
        assert len(pieces) in (256, 257), (lang, len(pieces))
        assert all('\n' not in p for p in pieces)
        u8[f'vocab.{lang}'] = '\n'.join(pieces).encode('utf-8')

    meta = {'model_id': 'ai4bharat/indic-conformer-600m-multilingual',
            'revision': '2a77d305038dfc502fd9464e7d028b90381976cb', 'format': 'multimodal.indic.pack.v1',
            'xscale': repr(float(xscale)), 'att_div': repr(float(att_div)), 'langs': ','.join(vciw.LANGS),
            'fe.n_fft': str(n_fft), 'fe.hop': str(hop), 'fe.win_length': str(w.shape[0]), 'fe.n_mels': '80',
            'fe.preemph': repr(float(np.float32(preemph))), 'fe.log_guard': repr(float(np.float32(guard))),
            'fe.std_eps': repr(float(np.float32(std_eps))),
            'fe.var_min': repr(float(2.0 ** -24)), 'blank_local': '256', 'sos_local': '256',
            'lstm_gate_order': 'iofc'}
    # header + contiguous data, sorted by name
    hdr, off, blobs = {}, 0, []
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name])
        dt = {np.dtype('float32'): 'F32', np.dtype('int32'): 'I32'}[a.dtype]
        b = a.astype('<' + a.dtype.str[1:]).tobytes()
        hdr[name] = {'dtype': dt, 'shape': list(a.shape), 'data_offsets': [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    for name in sorted(u8):
        b = u8[name]
        hdr[name] = {'dtype': 'U8', 'shape': [len(b)], 'data_offsets': [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hdr['__metadata__'] = meta
    hb = json.dumps(hdr, sort_keys=True, separators=(',', ':')).encode()
    hb += b' ' * ((8 - (8 + len(hb)) % 8) % 8)
    h = hashlib.sha256()
    with out.open('wb') as f:
        f.write(struct.pack('<Q', len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
            h.update(b)
    (out.parent / (out.name + '.preprocessor-code.txt')).write_text(str(code) + sub_code)
    print(json.dumps({'tensors': len(tensors), 'u8': len(u8), 'bytes': out.stat().st_size,
                      'data_sha256': h.hexdigest(), 'window_len': int(w.shape[0]), 'window_left_pad': left,
                      'fe': {'preemph': preemph, 'guard': guard, 'std_eps': std_eps,
                             'fb_shape': list(fb[0].shape), 'window_sum': float(w.sum())},
                      'ts_constants': sorted((n, list(b.shape)) for n, b in bufs.items())}))


if __name__ == '__main__':
    main()
