"""Print small constants feeding named nodes and the graph tail (no big weights loaded)."""
import sys, onnx, numpy as np
from onnx import numpy_helper
m = onnx.load(sys.argv[1], load_external_data=False)
g = m.graph
want = sys.argv[2].split(',')
for n in g.node:
    if n.op_type == 'Constant' and any(n.output[0].startswith(w) for w in want):
        t = numpy_helper.to_array(n.attribute[0].t) if n.attribute[0].t.raw_data or n.attribute[0].t.float_data else None
        if t is not None and t.size < 20:
            print(n.output[0], t.dtype, t.tolist())
for i in g.initializer:
    if i.name.startswith('onnx::Slice') or 'Constant_1970' in i.name:
        print('init', i.name, list(i.dims), i.data_location, [(e.key, e.value) for e in i.external_data])
nodes = [n for n in g.node if n.op_type not in ('Shape','Gather','Unsqueeze','Concat','Cast','Constant')]
for n in nodes[-12:]:
    print(n.op_type, n.name, list(n.input), list(n.output))
