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
