"""Prepare the pinned Parakeet encoder's exact depthwise CPU path."""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def optimize_encoder(source, destination):
    model = onnx.load(source)
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    replacement = []
    converted = 0
    for node in graph.node:
        if node.op_type != "ConvInteger":
            replacement.append(node)
            continue
        attributes = {item.name: helper.get_attribute_value(item) for item in node.attribute}
        weight = initializers[node.input[1]]
        values = numpy_helper.to_array(weight)
        group = attributes.get("group", 1)
        if group <= 1 or values.shape[0] != group or values.shape[1] != 1:
            replacement.append(node)
            continue

        if weight.data_type not in (TensorProto.UINT8, TensorProto.INT8) or len(node.input) != 4 or len(node.output) != 1:
            raise ValueError(f"unexpected depthwise convolution: {node.name}")
        activation, _, activation_zero, weight_zero = node.input
        producer = producers[activation]
        if producer.op_type != "DynamicQuantizeLinear" or producer.output[2] != activation_zero:
            raise ValueError(f"unexpected activation quantizer: {node.name}")
        zero_values = numpy_helper.to_array(initializers[weight_zero])
        if zero_values.dtype != values.dtype or (
            zero_values.ndim != 0 and zero_values.shape != (values.shape[0],)
        ):
            raise ValueError(f"unexpected weight zero point: {node.name}")

        # A centered activation has magnitude at most 255. Bound all partial
        # sums by 2**24 so FP32 convolution preserves the integer result.
        centered = values.astype(np.int32).reshape(values.shape[0], -1)
        centered -= zero_values.astype(np.int32).reshape(-1, 1)
        bound = int(255 * np.abs(centered).sum(axis=1, dtype=np.int64).max())
        if bound > 2**24:
            raise ValueError(f"depthwise sum exceeds the exact FP32 range: {node.name}")
        prefix = node.name + "_exact_fp32_"
        graph.initializer.append(
            numpy_helper.from_array(centered.reshape(values.shape).astype(np.float32), prefix + "weight")
        )
        convolution = helper.make_node(
            "Conv", [prefix + "centered", prefix + "weight"], [prefix + "sum"], name=prefix + "conv"
        )
        convolution.attribute.extend(node.attribute)
        replacement.extend([
            helper.make_node("Cast", [activation], [prefix + "activation"], to=TensorProto.FLOAT),
            helper.make_node("Cast", [activation_zero], [prefix + "zero"], to=TensorProto.FLOAT),
            helper.make_node("Sub", [prefix + "activation", prefix + "zero"], [prefix + "centered"]),
            convolution,
            helper.make_node("Cast", [prefix + "sum"], list(node.output), to=TensorProto.INT32),
        ])
        converted += 1

    if converted != 26:
        raise ValueError(f"expected 26 depthwise convolutions, found {converted}")
    del graph.node[:]
    graph.node.extend(replacement)
    onnx.save(model, destination)
    del model
    onnx.checker.check_model(str(destination))
