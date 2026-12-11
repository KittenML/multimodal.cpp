"""Dump graph structure of the vendor IndicConformer ONNX graphs (no weights loaded)."""
import sys, json, collections
import onnx
from onnx import numpy_helper

path = sys.argv[1]
m = onnx.load(path, load_external_data=False)
g = m.graph
inits = {i.name: (list(i.dims), i.data_type) for i in g.initializer}
print('opset', [(o.domain, o.version) for o in m.opset_import])
print('inputs', [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in g.input])
print('outputs', [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in g.output])
print('n_nodes', len(g.node), 'n_inits', len(inits))
print('op histogram', collections.Counter(n.op_type for n in g.node).most_common())
mode = sys.argv[2] if len(sys.argv) > 2 else 'layer0'
consumers = collections.defaultdict(list)
for n in g.node:
    for i in n.input:
        consumers[i].append(n)
if mode == 'layer0':
    for n in g.node:
        if ('layers.0/' in n.name or 'pre_encode' in n.name or 'pos_enc' in n.name or n.name.count('/') <= 1) and n.op_type not in ('Shape','Gather','Unsqueeze','Concat','Cast','Constant'):
            ins = [f"{i}{inits[i][0] if i in inits else ''}" for i in n.input]
            print(n.op_type, n.name, ins, list(n.output))
elif mode == 'inits':
    for k, v in inits.items():
        print(k, v)
