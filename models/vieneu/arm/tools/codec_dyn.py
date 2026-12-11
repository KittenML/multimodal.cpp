#!/usr/bin/env python3
"""Make the MOSS-Nano decode_step graph accept growing attention caches (Multimodal.cpp codec arm).

The vendor graph keeps a fixed-size shift-register KV cache per attention layer (context 500/800/1200/1600 slots,
empty slots marked position -1 and masked): every call concatenates the new keys, attends over ALL slots and keeps
the last `context` ones (Slice start -context). Declaring the cache length symbolic lets the same graph, the same
weights and the same ops run with a cache that starts EMPTY and grows by the new positions each call until it
reaches `context` (Slice(-context:) of a shorter tensor keeps everything; the window mask still uses the absolute
positions), so no work is spent on empty slots. Only input/output dims change; nodes, weights and the external data
file are untouched.
Usage: codec_dyn.py SRC.onnx DST.onnx   (DST in the same directory as SRC's external data)
"""
import sys
import onnx

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src, load_external_data=False)
g = m.graph
n = 0
for vi in list(g.input) + list(g.output):
    nm = vi.name
    dims = vi.type.tensor_type.shape.dim
    if 'cached_keys' in nm or 'cached_values' in nm:
        idx = int(nm.rsplit('_', 1)[1]); d = dims[2]
    elif 'cached_positions' in nm:
        idx = int(nm.rsplit('_', 1)[1]); d = dims[1]
    else:
        continue
    d.ClearField('dim_value'); d.dim_param = f'ctx{idx}_{"in" if vi in g.input else "out"}'; n += 1
del g.value_info[:]   # stale static intermediate shapes
onnx.save(m, dst)
print('dims made symbolic:', n)
