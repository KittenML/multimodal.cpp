#!/usr/bin/env python3
"""Reference corpus for the C++ text frontend port (lane vieneu-phone tool; build host, vendor venv).

Per input text: the vendor's normalize_to_chunks_v3_with_gaps(text, 256) chunks + gaps and, per chunk,
phonemize_text_with_emotions(chunk). Inputs: every board Vietnamese fixture text, plus synthetic long documents
(seeded concatenations with paragraph breaks, so packing, long-part cuts, short-chunk merges and 'para' gaps are
exercised), plus hand-written edge cases (emotion cues, quotes, brackets, numbers, URLs, English code-switching).
One JSON line per text: {"text","chunks","gaps","phonemes"}.
Run: sources/vieneu/venv/bin/python -I make_frontend_corpus.py --source sources/vieneu/code \
       --out frontend.jsonl FIXTURES.jsonl...
"""
import argparse, json, random, sys
from pathlib import Path

EDGE = [
    'Xin chào [cười] hôm nay trời đẹp quá!', '[thở dài] Mệt quá. [sigh]', 'Anh ấy nói: "Rồi sao nữa? Mình phải làm đến bao giờ?", đúng không anh?',
    'Giá là 3,5 triệu đồng (chưa gồm VAT). Gọi 0912 345 678 trước 8:30 sáng!', 'Truy cập https://vieneu.io/docs hoặc email support\x40kittenml.com nhé.',
    'Tôi dùng iPhone 15 Pro Max và MacBook M3 để làm việc từ năm 2023.', 'Chương một.\nNội dung chính bắt đầu ở đây, với rất nhiều chi tiết thú vị.',
    'Ừ.', 'Thế à?', '<|emotion_2|> Được rồi.', '[hắng giọng] Xin phép mọi người, tôi xin bắt đầu buổi họp hôm nay.',
    'Ngày 2/9/1945, Chủ tịch Hồ Chí Minh đọc Tuyên ngôn độc lập tại quảng trường Ba Đình, Hà Nội.',
    'Nhiệt độ hôm nay khoảng 35°C, độ ẩm 80%, gió cấp 3.', '« Tôi đi đây », cô ấy nói… rồi bước ra cửa.',
    '(Ghi chú: phần này sẽ được cập nhật sau.) Cảm ơn bạn đã đọc!', 'A. B. C.', 'Một hai ba bốn năm sáu bảy tám chín mười.',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--docs', type=int, default=300)
    ap.add_argument('fixtures', nargs='+')
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.source) / 'src'))
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions, normalize_to_chunks_v3_with_gaps
    texts = []
    for fx in a.fixtures:
        for line in open(fx, encoding='utf-8'):
            t = json.loads(line).get('text', '')
            if t:
                texts.append(t)
    rng = random.Random(20261113)
    docs = []
    for _ in range(a.docs):
        k = rng.randint(2, 14)
        parts = rng.sample(texts, k)
        doc = ''
        for p in parts:
            doc += (('\n' if rng.random() < 0.25 else ' ') if doc else '') + p
        docs.append(doc)
    # one very long sentence without terminal punctuation inside (forces word-level cuts)
    docs.append(' '.join(t.rstrip('.!?') for t in rng.sample(texts, 6)) + '.')
    n = 0
    with open(a.out, 'w', encoding='utf-8') as f:
        for t in texts + docs + EDGE:
            chunks, gaps = normalize_to_chunks_v3_with_gaps(t, max_chars=256)
            ph = [phonemize_text_with_emotions(c) for c in chunks]
            f.write(json.dumps(dict(text=t, chunks=chunks, gaps=gaps, phonemes=ph), ensure_ascii=False) + '\n')
            n += 1
    print(json.dumps(dict(texts=n)))


if __name__ == '__main__':
    main()
