"""Reference token entries (moshi tts.prepare_script) for every fixture text, as JSONL, for the C++ text front end
parity check (ky_cli entries --fixtures F > cpp.jsonl; compare line by line).
python -m models.kyutai.tools.entries_ref --fixtures A.jsonl [B.jsonl ...] --out ref.jsonl
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default="assets/kyutai")
    p.add_argument("--fixtures", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from sentencepiece import SentencePieceProcessor
    from moshi.models.tts import script_to_entries, TokenIds
    cfg = json.loads((Path(a.assets) / "model" / "config.json").read_text())
    tok = SentencePieceProcessor(str(Path(a.assets) / "model" / cfg["tokenizer_name"]))
    ids = TokenIds(card=cfg["text_card"] + 1)
    with open(a.out, "w") as f:
        for fx in a.fixtures:
            for line in open(fx):
                text = json.loads(line)["text"]
                es = script_to_entries(tok, ids, 12.5, [text], multi_speaker=True, padding_between=1)
                f.write(json.dumps([[e.tokens, e.text, e.padding] for e in es], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
