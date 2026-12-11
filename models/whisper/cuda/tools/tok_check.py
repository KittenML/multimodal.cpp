"""Compare the plugin's BPE encoder (tok_test) with openai-whisper's tiktoken encoder on test lines.
Run: python tok_check.py --tok-test ./tok_test --pack work/vcw/pack --lines lines.txt"""
import argparse
import json
import subprocess

from whisper.tokenizer import get_tokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--tok-test", required=True); ap.add_argument("--pack", required=True)
ap.add_argument("--lines", required=True); a = ap.parse_args()
lines = open(a.lines, encoding="utf-8").read().splitlines()
tok = get_tokenizer(True, num_languages=100, language="en", task="transcribe")
out = subprocess.run([a.tok_test, a.pack], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()
same = 0; rt = 0; diffs = []
for line, o in zip(lines, out):
    ours, r = o.split("\t"); ours = json.loads(ours); rt += r == "RT"
    ref = tok.encode(line)
    if ours == ref: same += 1
    elif len(diffs) < 8: diffs.append({"line": line[:60], "ours": ours[:20], "ref": ref[:20]})
print(json.dumps({"lines": len(lines), "identical": same, "roundtrip": rt, "diffs": diffs}, ensure_ascii=False, indent=1))
