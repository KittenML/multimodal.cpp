#!/usr/bin/env python3
"""BiRefNet Lite (ZhengPeng7/BiRefNet_lite) safetensors -> GGUF for models/media/birefnet.cc.

Activations in the engine are channel-last ([C, W, H] in ggml order), so weights are re-laid out here:
- a k x k convolution [O, I, KH, KW] becomes a matrix [O, KH*KW*I], column (ky*KW+kx)*I+c;
- eval-mode BatchNorm is folded into the weight and bias of the convolution before it;
- the decoder's image tiles and Swin's patch merging use our channel order, so the matching input columns are permuted.
"""

import argparse

import gguf
import numpy as np
from safetensors import safe_open

EPS = 1e-5  # torch.nn.BatchNorm2d and LayerNorm default


class Converter:
    def __init__(self, checkpoint, writer, ftype):
        self.file = safe_open(checkpoint, framework="numpy")
        self.writer = writer
        self.ftype = ftype
        self.used = set()

    def get(self, name):
        self.used.add(name)
        return self.file.get_tensor(name).astype(np.float64)

    def add(self, name, value, matrix=False):
        value = np.ascontiguousarray(value, dtype=np.float32)
        if matrix and self.ftype == "f16":
            value = value.astype(np.float16)
        self.writer.add_tensor(name, value)

    def linear(self, out, src, bias=True, columns=None):
        weight = self.get(src + ".weight")
        if columns is not None:
            weight = weight[:, columns]
        self.add(out + ".w", weight, matrix=True)
        if bias:
            self.add(out + ".b", self.get(src + ".bias"))

    def norm(self, out, src, order=None):
        for suffix, key in ((".w", ".weight"), (".b", ".bias")):
            value = self.get(src + key)
            self.add(out + suffix, value if order is None else value[order])

    def bn(self, src):
        scale = self.get(src + ".weight") / np.sqrt(self.get(src + ".running_var") + EPS)
        return scale, self.get(src + ".bias") - self.get(src + ".running_mean") * scale

    def columns(self, weight):
        """[O, I, KH, KW] -> [O, KH*KW*I]"""
        return weight.transpose(0, 2, 3, 1).reshape(weight.shape[0], -1)

    def conv(self, out, src, bn=None, permute=None):
        weight = self.get(src + ".weight")
        bias = self.get(src + ".bias") if src + ".bias" in self.file.keys() else 0.0
        if permute is not None:
            weight = weight[:, permute]
        if bn is not None:
            scale, shift = self.bn(bn)
            weight = weight * scale[:, None, None, None]
            bias = bias * scale + shift
        self.add(out + ".w", self.columns(weight), matrix=True)
        self.add(out + ".b", np.broadcast_to(bias, weight.shape[:1]))

    def block(self, out, src):
        """BasicDecBlk with ASPPDeformable."""
        self.conv(out + ".in", src + ".conv_in", bn=src + ".bn_in")
        self.conv(out + ".out", src + ".conv_out", bn=src + ".bn_out")
        att = src + ".dec_att"
        branches = [att + ".aspp1"] + [f"{att}.aspp_deforms.{i}" for i in range(3)]
        for i, branch in enumerate(branches):
            prefix = f"{out}.a{i}"
            # The offset and modulator convolutions read the same neighbourhood: one matrix, rows 2*k*k then k*k.
            heads = [branch + ".atrous_conv.offset_conv", branch + ".atrous_conv.modulator_conv"]
            w = np.concatenate([self.columns(self.get(h + ".weight")) for h in heads])
            b = np.concatenate([self.get(h + ".bias") for h in heads])
            # Zero rows up to a multiple of 16: ggml's CPU matmul runs 147 outputs at 103 GMAC/s and 160 at 266.
            pad = -len(b) % 16
            self.add(prefix + ".om.w", np.pad(w, ((0, pad), (0, 0))), matrix=True)
            self.add(prefix + ".om.b", np.pad(b, (0, pad)))
            self.conv(prefix + ".reg", branch + ".atrous_conv.regular_conv", bn=branch + ".bn")
        self.conv(out + ".pool", att + ".global_avg_pool.1", bn=att + ".global_avg_pool.2")
        # conv1 is 1x1 over the concatenation of the five branches: one matrix per branch, one shared bias.
        scale, shift = self.bn(att + ".bn1")
        merge = self.get(att + ".conv1.weight")[:, :, 0, 0] * scale[:, None]
        for i in range(5):
            self.add(f"{out}.merge{i}.w", merge[:, 256 * i : 256 * (i + 1)], matrix=True)
        self.add(out + ".merge.b", shift)

    def backbone(self):
        self.conv("bb.patch", "bb.patch_embed.proj")
        self.norm("bb.patch.norm", "bb.patch_embed.norm")
        for layer, depth in enumerate((2, 2, 6, 2)):
            dim = 96 << layer
            for index in range(depth):
                src, out = f"bb.layers.{layer}.blocks.{index}", f"bb.{layer}.{index}"
                self.norm(out + ".n1", src + ".norm1")
                self.norm(out + ".n2", src + ".norm2")
                for name, key in (("qkv", "attn.qkv"), ("proj", "attn.proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                    self.linear(f"{out}.{name}", f"{src}.{key}")
                table = self.get(src + ".attn.relative_position_bias_table")  # [169, heads]
                where = self.file.get_tensor(src + ".attn.relative_position_index")  # [49 query, 49 key]
                self.used.add(src + ".attn.relative_position_index")
                self.add(out + ".rpb", table[where].transpose(2, 0, 1))  # [heads, query, key]
            if layer < 3:
                # torch concatenates the 2x2 neighbours as (y0x0, y1x0, y0x1, y1x1); the engine as (y0x0, y0x1, y1x0, y1x1).
                order = np.concatenate([np.arange(dim) + part * dim for part in (0, 2, 1, 3)])
                src = f"bb.layers.{layer}.downsample"
                self.norm(f"bb.{layer}.down.norm", src + ".norm", order=order)
                self.linear(f"bb.{layer}.down", src + ".reduction", bias=False, columns=order)
            self.norm(f"bb.{layer}.outnorm", f"bb.norm{layer}")

    def decoder(self):
        self.block("sq", "squeeze_module.0")
        for n in (4, 3, 2, 1):
            self.block(f"d{n}", f"decoder.decoder_block{n}")
        for n, grid in ((5, 32), (4, 16), (3, 8), (2, 4), (1, 1)):
            # image2patches: torch channel c*G*G + hg*G + wg; the engine's is c + 3*(wg + G*hg).
            c, hg, wg = np.meshgrid(np.arange(3), np.arange(grid), np.arange(grid), indexing="ij")
            permute = np.empty(3 * grid * grid, dtype=np.int64)
            permute[(c + 3 * (wg + grid * hg)).ravel()] = (c * grid * grid + hg * grid + wg).ravel()
            self.conv(f"ipt{n}.in", f"decoder.ipt_blk{n}.conv1", permute=permute)
            self.conv(f"ipt{n}.out", f"decoder.ipt_blk{n}.conv_out")
        for n in (4, 3, 2):
            self.conv(f"lat{n}", f"decoder.lateral_block{n}.conv")
            self.conv(f"gdt{n}.conv", f"decoder.gdt_convs_{n}.0", bn=f"decoder.gdt_convs_{n}.1")
            self.conv(f"gdt{n}.attn", f"decoder.gdt_convs_attn_{n}.0")
        # conv_out1 is 1x1 over cat(decoder_block1 upsampled [96], ipt1 [24]).
        weight = self.get("decoder.conv_out1.0.weight")[:, :, 0, 0]
        self.add("final.up.w", weight[:, :96], matrix=True)
        self.add("final.ipt.w", weight[:, 96:], matrix=True)
        self.add("final.b", self.get("decoder.conv_out1.0.bias"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="model.safetensors of ZhengPeng7/BiRefNet_lite")
    parser.add_argument("output")
    parser.add_argument("--type", choices=("f32", "f16"), default="f32", help="matrix weights; biases and norms stay F32")
    args = parser.parse_args()
    writer = gguf.GGUFWriter(args.output, "birefnet")
    writer.add_name("BiRefNet Lite")
    writer.add_license("mit")
    converter = Converter(args.checkpoint, writer, args.type)
    converter.backbone()
    converter.decoder()
    # Training-only heads (multi-scale and gradient supervision) and BatchNorm counters are the only tensors left out.
    unused = sorted(
        k for k in set(converter.file.keys()) - converter.used
        if not (k.endswith("num_batches_tracked") or "conv_ms_spvn" in k or "gdt_convs_pred" in k)
    )
    assert not unused, f"unconverted tensors: {unused[:8]} ({len(unused)})"
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output} from {len(converter.used)} tensors")


if __name__ == "__main__":
    main()
