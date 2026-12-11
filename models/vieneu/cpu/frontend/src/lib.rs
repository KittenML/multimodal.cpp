//! VieNeu-TTS v3 Turbo text frontend for Multimodal.cpp (C ABI in ../vnfe.h).
//!
//! A line-by-line port of the vendor serving frontend (VieNeu-TTS @22dd2ef, Apache-2.0):
//!   phonemize_text.py: normalize_to_chunks_v3_with_gaps, _normalized_sentences_by_para,
//!     _normalize_sentence_keep_cues, _merge_short_chunks, phonemize_text_with_emotions
//!   core_utils.py: split_into_sentences (_scan_sentences), pack_sentences_into_chunks, _split_long_part,
//!     _balanced_cut, _classify_gap, max_expected_frames, syllable_count, gaps_to_silence
//! on top of the SEA-G2P 0.9.1 Rust core (the same code the vendor's Python wheel runs) and the HF
//! `tokenizers` crate 0.22.2 (the same code as the vendor's Python `tokenizers` 0.22.2).
//! Python `str` semantics are kept: lengths count code points, `isspace`/`strip` use Python's whitespace set.
use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use once_cell::sync::Lazy;
use regex::Regex;
use sea_g2p_rs::g2p::G2PEngine;
use sea_g2p_rs::lang::vi::Normalizer;
use sea_g2p_rs::punc::apply_punc_norm;
use tokenizers::Tokenizer;

// ------------------------------------------------------------------------------------------------ errors
thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}
fn set_err(msg: &str) {
    let c = CString::new(msg.replace('\0', " ")).unwrap_or_else(|_| CString::new("error").unwrap());
    LAST_ERR.with(|e| *e.borrow_mut() = c);
}

// ------------------------------------------------------------------------------------ Python str helpers
/// Python `str.isspace()` for one code point: Rust White_Space plus U+001C..U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}
fn py_rstrip(s: &str) -> &str {
    s.trim_end_matches(py_isspace)
}
fn py_len(s: &str) -> usize {
    s.chars().count()
}
/// Python `str.split()` without arguments.
fn py_split_ws(s: &str) -> Vec<&str> {
    s.split(py_isspace).filter(|t| !t.is_empty()).collect()
}
fn py_isdigit_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_numeric())
}
/// Python `re.split(pattern_with_one_group, s)`: text, group, text, group, ..., text.
fn py_split_keep(re: &Regex, s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut last = 0;
    for m in re.find_iter(s) {
        out.push(s[last..m.start()].to_string());
        out.push(m.as_str().to_string());
        last = m.end();
    }
    out.push(s[last..].to_string());
    out
}

// --------------------------------------------------------------------------------------------- patterns
static RE_NEWLINE_SPLIT: Lazy<Regex> = Lazy::new(|| Regex::new(r"[\r\n]+").unwrap());
static EMOTION_SPLIT_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\[[^\]]+\]|<\|emotion_\d+\|>").unwrap());
static EMOTION_TOKEN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"<\|emotion_\d+\|>").unwrap());
static FRAME_MARKUP_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"<\|emotion_\d+\|>|</?en>").unwrap());
// Python: re.compile(r'<en>.*?</en>|\S+', re.IGNORECASE | re.DOTALL), \S = not str.isspace()
static RE_TOKEN_KEEP_EN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)<en>.*?</en>|[^\s\x1c-\x1f]+").unwrap());

const ATTACHING_PUNCT: &str = ".,!?;:…)]}\"'’”";
const OPENERS: &str = "([{“‘«‹「『";
const CLOSERS: &str = ")]}”’»›」』";
const SYMMETRIC_QUOTE: char = '"';
const SENT_END_CHARS: &str = ".!?…";
const MINOR_PUNCT: &str = ",;:-–—";
const CONN_STRIP: &str = "\"'“”‘’()[]«»…";
const CHUNK_TAIL_SLACK: usize = 15;

static CONN_WORDS: Lazy<HashSet<&'static str>> =
    Lazy::new(|| "và nhưng hoặc song rồi nên vì nếu khi để do bởi".split(' ').collect());
static CONN_PAIRS: Lazy<HashSet<(&'static str, &'static str)>> = Lazy::new(|| {
    [
        ("sau", "khi"), ("trước", "khi"), ("trong", "khi"), ("mỗi", "khi"),
        ("đến", "khi"), ("tới", "khi"), ("cho", "nên"), ("cho", "đến"),
        ("bởi", "vì"), ("nếu", "như"), ("tuy", "nhiên"), ("thế", "nhưng"),
        ("vì", "vậy"), ("vì", "thế"), ("do", "đó"), ("sau", "đó"),
    ]
    .into_iter()
    .collect()
});
static NUMBER_WORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    ("không một mốt hai ba bốn tư năm lăm sáu bảy tám chín mười mươi trăm nghìn ngàn \
      triệu tỷ tỉ linh lẻ phẩy chấm")
        .split_whitespace()
        .collect()
});
const IPA_VOWELS: &str = "aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ";

fn emotion_k(inner: &str) -> Option<u32> {
    match inner {
        "chuckle" | "cười" | "cuoi" => Some(1),
        "sigh" | "thở dài" | "tho dai" => Some(2),
        "clear throat" | "hắng giọng" | "hang giong" => Some(3),
        _ => None,
    }
}

/// `_emotion_tag_token`: `[tag]` / `<|emotion_k|>` -> `<|emotion_k|>`, or None for an unknown `[...]`.
fn emotion_tag_token(tag: &str) -> Option<String> {
    let t = py_strip(tag);
    if t.starts_with("<|") {
        return Some(t.to_string());
    }
    let chars: Vec<char> = t.chars().collect();
    if chars.len() < 2 {
        return None;
    }
    let inner: String = chars[1..chars.len() - 1].iter().collect();
    let inner = py_strip(&inner).to_lowercase();
    emotion_k(&inner).map(|k| format!("<|emotion_{k}|>"))
}

// --------------------------------------------------------------------------------- core_utils: sentences
fn scan_sentences(text: &str, quote_aware: bool) -> (Vec<String>, bool) {
    let t: Vec<char> = text.chars().collect();
    let n = t.len();
    let mut sentences: Vec<String> = Vec::new();
    let (mut start, mut i) = (0usize, 0usize);
    let mut depth = 0i64;
    let mut in_quote = false;
    let is_trailing_close = |c: char| CLOSERS.contains(c) || "\"'’”".contains(c);
    while i < n {
        let ch = t[i];
        if quote_aware && ch == SYMMETRIC_QUOTE {
            in_quote = !in_quote;
        } else if quote_aware && OPENERS.contains(ch) {
            depth += 1;
        } else if quote_aware && CLOSERS.contains(ch) {
            if depth != 0 {
                depth -= 1;
            }
        } else if SENT_END_CHARS.contains(ch) && depth == 0 && !in_quote {
            let mut j = i + 1;
            while j < n && SENT_END_CHARS.contains(t[j]) {
                j += 1;
            }
            while j < n && is_trailing_close(t[j]) {
                j += 1;
            }
            if j >= n || py_isspace(t[j]) {
                sentences.push(t[start..j].iter().collect());
                start = j;
                i = j;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if start < n {
        sentences.push(t[start..].iter().collect());
    }
    let out = sentences
        .iter()
        .map(|s| py_strip(s).to_string())
        .filter(|s| !s.is_empty())
        .collect();
    (out, depth == 0 && !in_quote)
}

fn split_into_sentences(text: &str) -> Vec<String> {
    if text.is_empty() {
        return vec![];
    }
    let (s, balanced) = scan_sentences(text, true);
    if !balanced {
        return scan_sentences(text, false).0;
    }
    s
}

// ------------------------------------------------------------------------------------ core_utils: packing
fn conn_key(token: &str) -> String {
    token.trim_matches(|c: char| CONN_STRIP.contains(c)).to_lowercase()
}
fn tail_slack(max_chars: usize) -> usize {
    CHUNK_TAIL_SLACK.min(max_chars / 8)
}
fn fits(cur_len: usize, add_len: usize, max_chars: usize) -> bool {
    let total = if cur_len != 0 { cur_len + 1 + add_len } else { add_len };
    let slack = tail_slack(max_chars);
    total <= max_chars || (add_len <= slack && total <= max_chars + slack)
}
fn is_number_word(token: &str) -> bool {
    let key = conn_key(token);
    NUMBER_WORDS.contains(key.as_str()) || py_isdigit_str(&key)
}
fn span_len(words: &[String], start: usize, end: usize) -> usize {
    if end <= start {
        return 0;
    }
    words[start..end].iter().map(|w| py_len(w)).sum::<usize>() + (end - start - 1)
}

fn balanced_cut(words: &[String], start: usize, target: f64, max_chars: usize, min_left: usize) -> usize {
    let mut best_nat: Option<(f64, usize)> = None;
    let mut best_plain: Option<(f64, usize)> = None;
    let mut end_cap = start + 1;
    for j in (start + 1)..words.len() {
        let left = span_len(words, start, j);
        if left > max_chars {
            break;
        }
        end_cap = j;
        let key = conn_key(&words[j]);
        let prev = conn_key(&words[j - 1]);
        let nxt = if j + 1 < words.len() { conn_key(&words[j + 1]) } else { String::new() };
        let d = (left as f64 - target).abs();
        let inside_pair = CONN_PAIRS.contains(&(prev.as_str(), key.as_str()));
        let natural = (CONN_WORDS.contains(key.as_str()) || CONN_PAIRS.contains(&(key.as_str(), nxt.as_str())))
            && !CONN_WORDS.contains(prev.as_str());
        if natural && !inside_pair && left >= min_left && best_nat.map_or(true, |b| d < b.0) {
            best_nat = Some((d, j));
        }
        let plain_ok = !inside_pair && !(is_number_word(&words[j - 1]) && is_number_word(&words[j]));
        if plain_ok && best_plain.map_or(true, |b| d < b.0) {
            best_plain = Some((d, j));
        }
    }
    if let Some(b) = best_nat {
        return b.1;
    }
    if let Some(b) = best_plain {
        return b.1;
    }
    let mut end = end_cap;
    while end > start + 1 && CONN_PAIRS.contains(&(conn_key(&words[end - 1]).as_str(), conn_key(&words[end]).as_str())) {
        end -= 1;
    }
    end
}

fn split_long_part(part: &str, max_chars: usize) -> Vec<String> {
    let words: Vec<String> = RE_TOKEN_KEEP_EN.find_iter(part).map(|m| m.as_str().to_string()).collect();
    let min_left = max_chars / 3;
    let mut pieces = Vec::new();
    let mut start = 0usize;
    while start < words.len() {
        let rest = span_len(&words, start, words.len());
        if rest <= max_chars {
            pieces.push(words[start..].join(" "));
            break;
        }
        let mut full = start + 1;
        while full < words.len() && span_len(&words, start, full + 1) <= max_chars {
            full += 1;
        }
        if fits(span_len(&words, start, full), span_len(&words, full, words.len()), max_chars) {
            pieces.push(words[start..].join(" "));
            break;
        }
        let n_pieces = (rest + max_chars - 1) / max_chars;
        let end = balanced_cut(&words, start, rest as f64 / n_pieces as f64, max_chars, min_left);
        pieces.push(words[start..end].join(" "));
        start = end;
    }
    pieces
}

/// `RE_MINOR_PUNCT.split(s)`: split at whitespace runs that follow one of `, ; : - – —`.
fn split_minor_punct(s: &str) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let (mut start, mut i) = (0usize, 0usize);
    while i < c.len() {
        if py_isspace(c[i]) && i > 0 && MINOR_PUNCT.contains(c[i - 1]) {
            let mut j = i;
            while j < c.len() && py_isspace(c[j]) {
                j += 1;
            }
            out.push(c[start..i].iter().collect());
            start = j;
            i = j;
            continue;
        }
        i += 1;
    }
    out.push(c[start..].iter().collect());
    out
}

fn pack_sentences_into_chunks(sentences: &[String], max_chars: usize) -> Vec<String> {
    let mut final_chunks: Vec<String> = Vec::new();
    let mut buffer = String::new();
    for sentence in sentences {
        let sentence = py_strip(sentence);
        if sentence.is_empty() {
            continue;
        }
        if py_len(sentence) > max_chars {
            if !buffer.is_empty() {
                final_chunks.push(std::mem::take(&mut buffer));
            }
            for part in split_minor_punct(sentence) {
                let part = py_strip(&part).to_string();
                if part.is_empty() {
                    continue;
                }
                if fits(py_len(&buffer), py_len(&part), max_chars) {
                    buffer = if buffer.is_empty() { part } else { format!("{buffer} {part}") };
                } else {
                    if !buffer.is_empty() {
                        final_chunks.push(std::mem::take(&mut buffer));
                    }
                    buffer = part;
                    if py_len(&buffer) > max_chars {
                        let mut pieces = split_long_part(&buffer, max_chars);
                        let last = pieces.pop();
                        final_chunks.extend(pieces);
                        buffer = last.unwrap_or_default();
                    }
                }
            }
        } else if !buffer.is_empty() && !fits(py_len(&buffer), py_len(sentence), max_chars) {
            final_chunks.push(std::mem::take(&mut buffer));
            buffer = sentence.to_string();
        } else {
            buffer = if buffer.is_empty() { sentence.to_string() } else { format!("{buffer} {sentence}") };
        }
    }
    if !buffer.is_empty() {
        final_chunks.push(buffer);
    }
    final_chunks.iter().map(|c| py_strip(c).to_string()).filter(|c| !c.is_empty()).collect()
}

fn classify_gap(chunk: &str) -> &'static str {
    match py_rstrip(chunk).chars().last() {
        Some(c) if ".!?".contains(c) => "sentence",
        _ => "minor",
    }
}

fn effective_len(chunk: &str) -> usize {
    py_len(py_strip(&EMOTION_TOKEN_RE.replace_all(chunk, "")))
}

fn merge_short_chunks(mut chunks: Vec<String>, mut gaps: Vec<&'static str>, min_chars: usize) -> (Vec<String>, Vec<&'static str>) {
    while chunks.len() > 1 {
        let short: Vec<usize> = (0..chunks.len()).filter(|&i| effective_len(&chunks[i]) < min_chars).collect();
        if short.is_empty() {
            break;
        }
        // min(short, key=effective_len): the first index with the smallest value
        let mut i = short[0];
        for &k in &short[1..] {
            if effective_len(&chunks[k]) < effective_len(&chunks[i]) {
                i = k;
            }
        }
        // sides: R first, then L; max() keeps the first maximal (bool, -len) tuple
        let mut best: Option<((bool, i64), char)> = None;
        if i < chunks.len() - 1 {
            let key = (gaps[i] != "para", -(py_len(&chunks[i + 1]) as i64));
            best = Some((key, 'R'));
        }
        if i > 0 {
            let key = (gaps[i - 1] != "para", -(py_len(&chunks[i - 1]) as i64));
            if best.map_or(true, |b| key > b.0) {
                best = Some((key, 'L'));
            }
        }
        if best.unwrap().1 == 'R' {
            let nxt = chunks.remove(i + 1);
            chunks[i] = format!("{} {}", chunks[i], nxt);
            gaps.remove(i);
        } else {
            let cur = chunks.remove(i);
            chunks[i - 1] = format!("{} {}", chunks[i - 1], cur);
            gaps.remove(i - 1);
        }
    }
    (chunks, gaps)
}

fn gap_silence(g: &str) -> f32 {
    match g {
        "para" => 0.70,
        "minor" => 0.30,
        _ => 0.50,
    }
}

fn syllable_count(phonemes: &str) -> usize {
    let stripped = FRAME_MARKUP_RE.replace_all(phonemes, "");
    let mut total = 0usize;
    for tok in py_split_ws(&stripped) {
        let (mut groups, mut in_v, mut consonant_seen) = (0usize, false, true);
        for ch in tok.chars() {
            if IPA_VOWELS.contains(ch) {
                if !in_v && consonant_seen {
                    groups += 1;
                }
                in_v = true;
                consonant_seen = false;
            } else if "ːˈˌ".contains(ch) || ch.is_numeric() {
                if "ˈˌ".contains(ch) && groups > 0 {
                    in_v = false;
                    consonant_seen = true;
                } else {
                    in_v = false;
                }
            } else {
                in_v = false;
                consonant_seen = true;
            }
        }
        if tok.chars().any(|c| c.is_alphabetic()) {
            total += groups.max(1);
        }
    }
    total
}

fn is_cue_only(phonemes: &str) -> bool {
    phonemes.contains("<|emotion_") && !FRAME_MARKUP_RE.replace_all(phonemes, "").chars().any(|c| c.is_alphabetic())
}

/// `max_expected_frames` (frame cap slack 24, 2.0 frames per phoneme, syllable cap 13 + 5 per extra syllable).
fn max_expected_frames(phonemes: &str) -> i32 {
    let eff_len = py_len(&FRAME_MARKUP_RE.replace_all(phonemes, ""));
    let mut cap = 24 + 2 * eff_len as i64;
    if is_cue_only(phonemes) {
        return cap.min(13) as i32;
    }
    if !phonemes.contains("<|emotion_") {
        let syl = syllable_count(phonemes).max(1);
        if syl <= 4 && eff_len <= 24 * syl {
            cap = cap.min(13 + 5 * (syl as i64 - 1));
        }
    }
    cap as i32
}

// ----------------------------------------------------------------------------------------- the frontend
pub struct Frontend {
    norm: Normalizer,
    g2p: G2PEngine,
    tok: Tokenizer,
}

#[allow(dead_code)]
fn assert_sync<T: Sync + Send>() {}
#[allow(dead_code)]
fn _frontend_is_sync() {
    assert_sync::<Frontend>();
}

pub struct Chunk {
    pub text: String,
    pub phonemes: String,
    pub ids: Vec<i32>,
    pub max_frames: i32,
    pub pause_before_s: f32,
}

impl Frontend {
    pub fn new(sea_g2p_bin: &str, tokenizer_json: &str) -> Result<Self, String> {
        let norm = Normalizer::new("vi", Some(sea_g2p_bin));
        let g2p = G2PEngine::new(sea_g2p_bin).map_err(|e| format!("sea_g2p dictionary: {e}"))?;
        let tok = Tokenizer::from_file(tokenizer_json).map_err(|e| format!("tokenizer.json: {e}"))?;
        Ok(Frontend { norm, g2p, tok })
    }

    /// SEAPipeline("vi").run(text, punc_norm)
    fn pipeline_run(&self, text: &str, punc_norm: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        let normalized = self.norm.normalize(text, punc_norm);
        self.g2p.phonemize(&normalized)
    }

    fn normalize_sentence_keep_cues(&self, sentence: &str) -> String {
        if !sentence.contains('[') && !sentence.contains("<|emotion_") {
            return self.norm.normalize(sentence, false);
        }
        let mut parts: Vec<String> = Vec::new();
        for (i, part) in py_split_keep(&EMOTION_SPLIT_RE, sentence).into_iter().enumerate() {
            if i % 2 == 1 {
                parts.push(emotion_tag_token(&part).unwrap_or(part));
            } else if !py_strip(&part).is_empty() {
                parts.push(self.norm.normalize(&part, false));
            }
        }
        parts.into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join(" ")
    }

    fn normalized_sentences_by_para(&self, text: &str, keep_cues: bool) -> Vec<Vec<String>> {
        let mut out = Vec::new();
        for para in RE_NEWLINE_SPLIT.split(text) {
            if py_strip(para).is_empty() {
                continue;
            }
            let sentences = split_into_sentences(para);
            if sentences.is_empty() {
                continue;
            }
            if keep_cues {
                out.push(sentences.iter().map(|s| self.normalize_sentence_keep_cues(s)).collect());
            } else {
                out.push(sentences.iter().map(|s| self.norm.normalize(s, false)).collect());
            }
        }
        out
    }

    /// normalize_to_chunks_v3_with_gaps
    pub fn chunks_with_gaps(&self, text: &str, max_chars: usize, min_chunk_chars: usize) -> (Vec<String>, Vec<&'static str>) {
        if text.is_empty() {
            return (vec![], vec![]);
        }
        let keep_cues = text.contains('[') || text.contains("<|emotion_");
        let mut chunks: Vec<String> = Vec::new();
        let mut gaps: Vec<&'static str> = Vec::new();
        for sentences in self.normalized_sentences_by_para(text, keep_cues) {
            let para_chunks = pack_sentences_into_chunks(&sentences, max_chars);
            if para_chunks.is_empty() {
                continue;
            }
            if !chunks.is_empty() {
                gaps.push("para");
            }
            for (j, ch) in para_chunks.into_iter().enumerate() {
                if j > 0 {
                    gaps.push("sentence");
                }
                chunks.push(ch);
            }
        }
        let chunks: Vec<String> = chunks.iter().map(|c| apply_punc_norm(c)).collect();
        let gaps: Vec<&'static str> =
            gaps.iter().enumerate().map(|(i, &g)| if g == "para" { g } else { classify_gap(&chunks[i]) }).collect();
        merge_short_chunks(chunks, gaps, min_chunk_chars)
    }

    /// phonemize_text_with_emotions
    pub fn phonemize_with_emotions(&self, text: &str) -> String {
        if !text.contains('[') && !text.contains("<|emotion_") {
            return self.pipeline_run(text, true);
        }
        let mut out = String::new();
        for (i, part) in py_split_keep(&EMOTION_SPLIT_RE, text).into_iter().enumerate() {
            let token = if i % 2 == 1 { emotion_tag_token(&part) } else { None };
            if let Some(tok) = token {
                out = if out.is_empty() { tok } else { format!("{out} {tok}") };
                continue;
            }
            let ph = if !part.is_empty() && !py_strip(&part).is_empty() { self.pipeline_run(&part, false) } else { String::new() };
            if ph.is_empty() {
                continue;
            }
            if out.is_empty() {
                out = ph;
            } else if ATTACHING_PUNCT.contains(ph.chars().next().unwrap()) {
                out.push_str(&ph);
            } else {
                out.push(' ');
                out.push_str(&ph);
            }
        }
        apply_punc_norm(&out)
    }

    pub fn encode(&self, phonemes: &str) -> Result<Vec<i32>, String> {
        let enc = self.tok.encode(phonemes, false).map_err(|e| format!("tokenizer: {e}"))?;
        Ok(enc.get_ids().iter().map(|&x| x as i32).collect())
    }

    pub fn prepare(&self, text: &str, max_chars: usize, min_chunk_chars: usize) -> Result<Vec<Chunk>, String> {
        let (chunks, gaps) = self.chunks_with_gaps(text, max_chars, min_chunk_chars);
        let mut out = Vec::with_capacity(chunks.len());
        for (ci, chunk) in chunks.into_iter().enumerate() {
            let phonemes = self.phonemize_with_emotions(&chunk);
            let ids = self.encode(&phonemes)?;
            let max_frames = max_expected_frames(&phonemes);
            let pause_before_s = if ci == 0 { 0.0 } else { gap_silence(gaps[ci - 1]) };
            out.push(Chunk { text: chunk, phonemes, ids, max_frames, pause_before_s });
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------- C ABI
pub struct VnfeResult {
    chunks: Vec<Chunk>,
    cstr: Vec<(CString, CString)>,
}

fn cstr_arg<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }.to_str().ok()
}

#[no_mangle]
pub extern "C" fn vnfe_create(sea_g2p_bin: *const c_char, tokenizer_json: *const c_char) -> *mut Frontend {
    let r = catch_unwind(|| {
        let (Some(b), Some(t)) = (cstr_arg(sea_g2p_bin), cstr_arg(tokenizer_json)) else {
            set_err("vnfe_create: null or non-UTF-8 path");
            return std::ptr::null_mut();
        };
        match Frontend::new(b, t) {
            Ok(fe) => Box::into_raw(Box::new(fe)),
            Err(e) => {
                set_err(&e);
                std::ptr::null_mut()
            }
        }
    });
    r.unwrap_or_else(|_| {
        set_err("vnfe_create: panic");
        std::ptr::null_mut()
    })
}

#[no_mangle]
pub extern "C" fn vnfe_destroy(fe: *mut Frontend) {
    if !fe.is_null() {
        unsafe { drop(Box::from_raw(fe)) };
    }
}

#[no_mangle]
pub extern "C" fn vnfe_prepare(fe: *mut Frontend, text: *const c_char, max_chars: i32, min_chunk_chars: i32) -> *mut VnfeResult {
    if fe.is_null() || max_chars <= 0 || min_chunk_chars < 0 {
        set_err("vnfe_prepare: bad arguments");
        return std::ptr::null_mut();
    }
    let Some(text) = cstr_arg(text) else {
        set_err("vnfe_prepare: text is null or not UTF-8");
        return std::ptr::null_mut();
    };
    let fe = unsafe { &*fe };
    let r = catch_unwind(AssertUnwindSafe(|| fe.prepare(text, max_chars as usize, min_chunk_chars as usize)));
    match r {
        Ok(Ok(chunks)) => {
            let cstr = chunks
                .iter()
                .map(|c| {
                    (CString::new(c.text.replace('\0', "")).unwrap(), CString::new(c.phonemes.replace('\0', "")).unwrap())
                })
                .collect();
            Box::into_raw(Box::new(VnfeResult { chunks, cstr }))
        }
        Ok(Err(e)) => {
            set_err(&e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_err("vnfe_prepare: panic in the frontend");
            std::ptr::null_mut()
        }
    }
}

#[repr(C)]
pub struct VnfeChunk {
    text: *const c_char,
    phonemes: *const c_char,
    ids: *const i32,
    n_ids: i32,
    max_frames: i32,
    pause_before_s: f32,
}

#[no_mangle]
pub extern "C" fn vnfe_result_count(r: *const VnfeResult) -> i32 {
    if r.is_null() {
        return 0;
    }
    unsafe { &*r }.chunks.len() as i32
}

#[no_mangle]
pub extern "C" fn vnfe_result_chunk(r: *const VnfeResult, i: i32, out: *mut VnfeChunk) -> i32 {
    if r.is_null() || out.is_null() {
        return -1;
    }
    let r = unsafe { &*r };
    if i < 0 || i as usize >= r.chunks.len() {
        return -1;
    }
    let c = &r.chunks[i as usize];
    let (t, p) = &r.cstr[i as usize];
    unsafe {
        *out = VnfeChunk {
            text: t.as_ptr(),
            phonemes: p.as_ptr(),
            ids: c.ids.as_ptr(),
            n_ids: c.ids.len() as i32,
            max_frames: c.max_frames,
            pause_before_s: c.pause_before_s,
        };
    }
    0
}

#[no_mangle]
pub extern "C" fn vnfe_result_free(r: *mut VnfeResult) {
    if !r.is_null() {
        unsafe { drop(Box::from_raw(r)) };
    }
}

#[no_mangle]
pub extern "C" fn vnfe_debug(fe: *mut Frontend, text: *const c_char, max_chars: i32, min_chunk_chars: i32, what: i32) -> *mut c_char {
    if fe.is_null() || max_chars <= 0 {
        return std::ptr::null_mut();
    }
    let Some(text) = cstr_arg(text) else { return std::ptr::null_mut() };
    let fe = unsafe { &*fe };
    let r = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let (chunks, gaps) = fe.chunks_with_gaps(text, max_chars as usize, min_chunk_chars.max(0) as usize);
        Ok(match what {
            0 => chunks.join("\n"),
            1 => gaps.join("\n"),
            2 => chunks.iter().map(|c| fe.phonemize_with_emotions(c)).collect::<Vec<_>>().join("\n"),
            _ => {
                let mut lines = Vec::new();
                for c in &chunks {
                    let ids = fe.encode(&fe.phonemize_with_emotions(c))?;
                    let mf = max_expected_frames(&fe.phonemize_with_emotions(c));
                    lines.push(format!("{mf}|{}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")));
                }
                lines.join("\n")
            }
        })
    }));
    match r {
        Ok(Ok(s)) => CString::new(s.replace('\0', "")).unwrap().into_raw(),
        _ => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn vnfe_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe { drop(CString::from_raw(s)) };
    }
}

#[no_mangle]
pub extern "C" fn vnfe_last_error() -> *const c_char {
    LAST_ERR.with(|e| e.borrow().as_ptr())
}
