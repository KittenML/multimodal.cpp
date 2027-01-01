# Media quality checks

Capture the accepted build, a fresh run of that build, and the candidate with the same fixture and seed settings. For a precision check, use an unquantized BF16 or F16 reference and repeat. Start a fresh server for each capture. Use the GPU that runs the affected model.

Run InferenceKit from its current main revision, recorded here as `6352d43dc5dc3ded6342582dc4bca559d7c1d126`. Keep the evidence directories, including request bodies and generated files.

```sh
ik() {
  uvx --from 'git+https://github.com/KittenML/inferencekit.git@6352d43dc5dc3ded6342582dc4bca559d7c1d126' inferencekit "$@"
}
export INFERENCEKIT_RUNS_DIR="$PWD/media-captures"
ik bench image --base-url http://127.0.0.1:8125 --model flux-2-klein-4b \
  --model-revision "$REVISION" --dtype "$DTYPE" --quant "$QUANT" \
  --prompts tools/media-quality/flux-2-klein-4b.jsonl \
  --label "$LABEL" --engine-version "$BUILD" --gpu-name "$GPU" --rounds 3 --seed-base 9183
```

For video, use `ik bench clip --clips tools/media-quality/wan2.2-ti2v-5b.jsonl` with the matching `--model`, label, build and seed settings. With the candidate still serving, run `ik gates clip --base-url http://127.0.0.1:8125 --clips tools/media-quality/wan2.2-ti2v-5b.jsonl --bench-evidence "$CANDIDATE_ID" --python "$METRICS_PYTHON"`. Pass its evidence record as `--candidate-gates`. If the native endpoint needs a model selector with a precision suffix, run `python3 tools/media-quality/route.py "$SELECTOR" --backend-port 8124 --port 8125` alongside the server for each capture.

Compare the three evidence records using Python with PyAV, NumPy, Torch and LPIPS. FFmpeg decodes motion and wraps each PNG as a lossless one-frame video for InferenceKit.

```sh
python3 tools/check_media_quality.py \
  --reference "$REF/evidence.json" --repeat "$REPEAT/evidence.json" \
  --candidate "$CANDIDATE/evidence.json" --metrics-python "$METRICS_PYTHON" \
  --output media-review
```

Open `media-review/index.html`. The command returns 2 for an observed quality failure or 3 when the release decision remains UNPROVEN without an observed failure. Add `--track precision` for the full-reference precision comparison. Use `--policy` with a calibrated JSON policy keyed by model ID and track for diagnostic scoring. The pinned InferenceKit media records lack pre-capture policy binding, so retrospective scores cannot qualify a release PASS. Regression uses `margins` with `psnr_db`, `ssim` and `lpips`. Precision uses `budget` with `psnr_db_min`, `ssim_min` and `lpips_max`. Video tracks also use `motion_margin` in mean absolute luma change units. Establish margins from repeated references and deliberately damaged controls before scoring candidates.

Supply `--review` with a JSON record containing `reference_evidence_id`, `candidate_evidence_id`, `reviewer`, `date`, `clips` such as `["r0/fox"]` and a `verdict` of `acceptable` or `not_acceptable`. Use `--clip-revision` with an exact cached OpenAI CLIP checkpoint revision and a Python environment with Transformers for the optional prompt-match screen. Screen results are diagnostic. Publisher pixel comparisons require evidence that both runs used the same initial noise.
