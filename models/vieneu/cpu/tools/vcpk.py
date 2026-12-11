"""VCPK tensor pack writer (format: see ../vcpk.h). dtype codes: 0 float32, 1 int32, 2 uint8 (raw bytes)."""
import hashlib, struct
import numpy as np

DTYPES = {np.dtype(np.float32): 0, np.dtype(np.int32): 1, np.dtype(np.uint8): 2}


def write(path, tensors):
    names = list(tensors)
    hdr = 16 + len(names) * 120
    off = (hdr + 63) // 64 * 64
    entries, blobs = [], []
    for n in names:
        a = np.ascontiguousarray(tensors[n])
        assert a.dtype in DTYPES, (n, a.dtype)
        assert len(n.encode()) < 64, n
        shp = list(a.shape) + [0] * (4 - a.ndim)
        entries.append(struct.pack('<64sII4QQQ', n.encode(), DTYPES[a.dtype], a.ndim, *shp, off, a.nbytes))
        blobs.append((off, a.tobytes()))
        off = (off + a.nbytes + 63) // 64 * 64
    with open(path, 'wb') as f:
        f.write(b'VCPKv001' + struct.pack('<Q', len(names)))
        for e in entries:
            f.write(e)
        for o, b in blobs:
            f.seek(o); f.write(b)
        f.truncate(max(off, hdr))
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()
