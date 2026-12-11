#!/usr/bin/env python3
"""Lint the kernel registration files (vc/kernel_registry.h): every kernels/<hw>/<dir>/kernels.def line is
MM_KERNEL(family, name, hw, launcher, "dtypes", determinism) with
  - hw matching the directory (gpu -> cuda, hip -> hip, cpu -> cpu),
  - family == the directory name for shared families (lane-specific dirs kernels/<hw>/<model>/ may use any family),
  - determinism in BitExactVsRef | BatchInvariant | Tolerance,
  - (family, name, hw) and launcher symbols unique across the tree.
Exit 1 with one line per problem. Usage: lint_xmacro.py [repo root]"""
import os
import re
import sys

SHARED = {"gpu": {"decode_step", "attention", "gemm", "conv", "rnn", "norm", "sampler", "signal"},
          "hip": {"decode_step", "attention", "gemm", "conv", "rnn", "norm", "sampler", "signal"},
          "cpu": {"x86", "arm"}}
HW = {"gpu": "cuda", "hip": "hip", "cpu": "cpu"}
DET = {"BitExactVsRef", "BatchInvariant", "Tolerance"}
LINE = re.compile(r'^\s*MM_KERNEL\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*("[^"]*")\s*,\s*(\w+)\s*\)\s*$')


def main(root):
    problems, seen, launchers = [], {}, {}
    base = os.path.join(root, "kernels")
    for hw in sorted(os.listdir(base)):
        if not os.path.isdir(os.path.join(base, hw)):
            continue
        if hw not in HW:
            problems.append("kernels/%s: unknown hardware directory" % hw)
            continue
        for d in sorted(os.listdir(os.path.join(base, hw))):
            path = os.path.join(base, hw, d, "kernels.def")
            if not os.path.isfile(path):
                continue
            for n, raw in enumerate(open(path, encoding="utf-8"), 1):
                line = raw.split("//", 1)[0].strip()
                if not line:
                    continue
                where = "kernels/%s/%s/kernels.def:%d" % (hw, d, n)
                m = LINE.match(line)
                if not m:
                    problems.append("%s: not a MM_KERNEL(family, name, hw, launcher, \"dtypes\", determinism) line" % where)
                    continue
                family, name, khw, launcher, _dtypes, det = m.groups()
                if khw != HW[hw]:
                    problems.append("%s: hw '%s' in a %s directory (expected %s)" % (where, khw, hw, HW[hw]))
                if d in SHARED[hw] and family != d:
                    problems.append("%s: family '%s' registered in the '%s' family directory" % (where, family, d))
                if det not in DET:
                    problems.append("%s: determinism '%s' not in %s" % (where, det, sorted(DET)))
                key = (family, name, khw)
                if key in seen:
                    problems.append("%s: duplicate kernel %s (first at %s)" % (where, key, seen[key]))
                seen[key] = where
                if launcher in launchers:
                    problems.append("%s: launcher %s already registered at %s" % (where, launcher, launchers[launcher]))
                launchers[launcher] = where
    for p in problems:
        print(p)
    print("xmacro lint: %d kernels, %d problems" % (len(seen), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..")))
