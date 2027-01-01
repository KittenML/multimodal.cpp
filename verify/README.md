# Check that your machine computes the models correctly

After installing Multimodal.cpp, or changing a driver or graphics card:

```sh
python3 verify/models.py parakeet kokoro                 # each model's default precision, on the GPU
python3 verify/models.py parakeet --precision all        # every precision that runs here
python3 verify/models.py parakeet --device cpu           # or rocm:0, metal
python3 verify/models.py parakeet --memcheck             # NVIDIA, with compute-sanitizer from the CUDA toolkit
python3 verify/models.py --all --out results.md          # everything; downloads every model
```

It needs Python 3.9 or newer and nothing else. It runs the installed `multimodal`, so it downloads the models you name,
plus Kokoro (which makes the test recordings) and Whisper Turbo (which listens to made speech).

```
| result | model    | precision | device | check      | seconds | what was seen                              |
| PASS   | parakeet | q8_0      | cuda:0 | transcribe |     1.2 | 0% of words wrong: The quick brown fox ... |
```

## What a PASS means

| task | the check | how strong |
|---|---|---|
| transcription | writes the words that were spoken (at most 15% wrong) | good |
| forced alignment | every word is timed, in order, near where an even reading would say it | basic |
| speech, voice cloning | Whisper hears the given sentence in it (at most 25% wrong), and its length is sensible | good |
| sound classification | names speech as speech | basic |
| speaker embeddings | the same voice scores closer than a different voice | basic |
| pictures, edits | not one flat colour, not noise; an edit changes the picture | weak: it cannot tell what the picture shows |
| video | the same, and something moves | weak |
| other tasks | `NOT CHECKED` | none |

A run also fails when the program picked another precision or device than you asked for. It cannot see an engine that
moves part of the work to the CPU by itself. The script exits with 1 when a check fails or none passes.

This is a check of results, not a proof. A kernel that is slightly wrong can still pass. `--memcheck` adds NVIDIA's
checker for reads and writes outside an array; it does not look for races, and it cannot see an error inside one large
buffer. The shared NVIDIA and AMD kernels also have their own test against a double-precision reference:
[`kernels/gpu`](../kernels/gpu/README.md).

## Is a new version slower?

```sh
python3 verify/pairs.py old/bin/multimodal new/bin/multimodal whisper-turbo hello.wav --device cuda:0
```

It runs the same command with both programs in turn, ten times each, and prints the median time of the whole command, of
loading the model, and of everything else. Use it when a single run looks slower: on a busy computer one run says little.

## Proofs (for developers)

```sh
python3 verify/proofs/run.py          # needs CBMC 6; about 1.5 minutes
python3 verify/proofs/run.py --list
```

[CBMC](https://github.com/diffblue/cbmc) checks a C function against every input up to a stated size, not only the
inputs a test tries. CI runs this on every pull request. These are bounds checks on WAV uploads, which come from a
client, and nothing more.

| proof | what holds | for |
|---|---|---|
| `prove_scan` | finding the samples of a WAV upload reads only inside the upload, ends, and on success reports a data range inside it and a sample format the reader handles | any bytes, any length up to 4 GiB |
| `prove_sample_*` | taking the next frame and reading a channel of it reads only inside the upload | every position and channel, the five sample formats, uploads up to 4 GiB |

The proofs read the header the product compiles, `core/include/vc/wav_scan.h`, which `vc::decode_wav` uses.

**Assumed**: CBMC and its SAT solver (CaDiCaL) are right; CBMC reads the header as C and the product compiles it as
C++; allocation succeeds; the caller passes the upload's true length.

**Not proved**: the C++ around these functions (the output buffer, resampling); the Whisper and Indic runners' own WAV
readers; `ffmpeg`, which decodes other containers; what the audio sounds like; any GPU kernel; any concurrency.

The run then plants four bugs, one at a time, and fails unless a proof reports each: among them the cause of a fault
that fuzzing once found (a 12-bit sample size let through to the reader, which then read past the upload). A new proof
comes with at least one planted bug.
