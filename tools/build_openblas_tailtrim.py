#!/usr/bin/env python3
"""Transform exactly one independently audited Windows OpenBLAS binary."""
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile

SOURCE_SHA = '0486735c359a67419d8832e3c40e2837f8762baebcdf4b62d3b18c91f9ece12e'
OUTPUT_SHA = '930fb84e29873910226fd4aede1abb74fa82e984ba7808df76fb635811ac5497'
SOURCE_BYTES, RETAINED_BYTES = 51379251, 44474368
PE_OFFSET, COFF_OFFSET, OPTIONAL_OFFSET = 128, 132, 152
SECTION_COUNT = COFF_OFFSET + 2
SYMBOL_TABLE = COFF_OFFSET + 8
IMAGE_SIZE = OPTIONAL_OFFSET + 56
CHECKSUM = OPTIONAL_OFFSET + 64
EXPECTED_IMAGE_SIZE, EXPECTED_CHECKSUM = 44539904, 44482010

def transform(data):
    if len(data) != SOURCE_BYTES or hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError('exact OpenBLAS input SHA/size differs')
    if data[:2] != b'MZ' or data[PE_OFFSET:PE_OFFSET+4] != b'PE\0\0':
        raise ValueError('exact PE header differs')
    result=bytearray(data[:RETAINED_BYTES])
    struct.pack_into('<H',result,SECTION_COUNT,11)
    struct.pack_into('<II',result,SYMBOL_TABLE,0,0)
    struct.pack_into('<I',result,IMAGE_SIZE,EXPECTED_IMAGE_SIZE)
    struct.pack_into('<I',result,CHECKSUM,EXPECTED_CHECKSUM)
    if hashlib.sha256(result).hexdigest()!=OUTPUT_SHA:
        raise ValueError('exact audited candidate SHA differs')
    return result

def main(source,destination):
    src=Path(source)
    if src.is_symlink() or not src.is_file(): raise ValueError('source must be a regular file')
    result=transform(src.read_bytes())
    target=Path(destination)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='wb',prefix='.openblas-',suffix='.tmp',dir=target.parent,delete=False) as out:
            temporary=Path(out.name)
            out.write(result)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary,target)
        temporary=None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f'OpenBLAS fixed candidate {OUTPUT_SHA} {len(result)} bytes')

if __name__ == '__main__':
    if len(sys.argv)!=3: raise SystemExit('usage: build_openblas_tailtrim.py EXACT_DLL NEW_DLL')
    main(*sys.argv[1:])
