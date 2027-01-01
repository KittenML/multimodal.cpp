#!/usr/bin/env python3
"""Pair retained InferenceKit media requests and inspect their timing and outputs."""

import argparse
from dataclasses import dataclass
import hashlib
import html
import json
import math
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path


INFERENCEKIT_COMMIT = "6352d43dc5dc3ded6342582dc4bca559d7c1d126"
LABELS = ("reference", "repeat", "candidate")
MEDIA = {"image_benchmark": ("png", "img"), "clip_benchmark": ("mp4", "video")}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def retained_file(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or changed artifact {relative} in {root}")
    return path


@dataclass
class Sample:
    request: dict
    output: Path | None
    body: dict | None
    artifact_error: str | None


@dataclass
class Capture:
    record: dict
    samples: dict[tuple, Sample]


def load_capture(evidence):
    evidence = evidence.resolve()
    root = evidence.parent
    record = json.loads(evidence.read_text())
    kind = record["kind"]
    if kind not in MEDIA:
        raise ValueError(f"{evidence} is not an InferenceKit image or clip benchmark")
    artifacts = {item["role"]: item for item in record["artifacts"]}

    def read(role):
        artifact = artifacts[role]
        return retained_file(root, artifact["path"], artifact["sha256"])

    rows = [json.loads(line) for line in read("requests").read_text().splitlines() if line]
    index = None
    files = {}
    index_error = "The capture has no retained output index"
    if "outputs_index" in artifacts:
        try:
            index = read("outputs_index")
            files = json.loads(index.read_text())["files"]
        except (OSError, KeyError, ValueError) as error:
            index = None
            index_error = str(error)
    ext, _ = MEDIA[kind]
    samples = {}
    positions = set()
    label = record["identity"]["engine"]["name"]
    for row in rows:
        key = (row["id"], row["round"], row["seed"])
        case, round_number, seed = key
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", case) or not isinstance(round_number, int)
                or round_number < 0 or not isinstance(seed, int)):
            raise ValueError(f"Invalid case or round {key} in {evidence}")
        if (case, round_number) in positions:
            raise ValueError(f"Duplicate case and round {key} in {evidence}")
        positions.add((case, round_number))
        output = None
        body = None
        error = None
        if row.get("ok"):
            try:
                if index is None:
                    raise ValueError(index_error)
                extension = row.get("format") if kind == "clip_benchmark" else ext
                if extension not in ("png", "mp4", "webm", "mkv", "mov", "avi"):
                    raise ValueError(f"Unsupported retained media format {extension!r}")
                relative = f"r{round_number}/{case}.{extension}"
                base = index.parent if kind == "clip_benchmark" else root
                if kind == "image_benchmark":
                    relative = str(index.parent.relative_to(root) / relative)
                expected = row["out_sha256"]
                if files.get(relative) != expected:
                    raise ValueError("Output index disagrees with the request")
                output = retained_file(base, relative, expected)
                request_path = (root / "inputs" / label / f"r{round_number}" / f"{case}.json").resolve()
                if request_path.is_relative_to(root) and request_path.is_file():
                    body = json.loads(request_path.read_text())
                else:
                    error = "The capture has no retained request body"
            except (KeyError, OSError, ValueError) as exc:
                error = str(exc)
        samples[key] = Sample(row, output, body, error)
    return Capture(record, samples)


def workload_id(record):
    workload = record["identity"]["workload"]
    fixture = workload.get("prompt_set", workload.get("clip_set"))
    if not fixture or not fixture.get("sha256"):
        raise ValueError("Capture has no fixture digest")
    return fixture["sha256"]


def model_id(record):
    model = record["identity"]["model"]
    model_name = model["id"]
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Give captures with a model ID")
    return model_name.split(":", 1)[0], model.get("revision")


def requested_input(sample):
    if not isinstance(sample.body, dict):
        return None
    settings = dict(sample.body)
    if "prompt" not in settings or settings.get("seed") != sample.request["seed"]:
        return None
    for key in ("model", "model_revision", "dtype", "quant"):
        settings.pop(key, None)
    return settings


def shape(row, kind):
    keys = ("width", "height") if kind == "image_benchmark" else ("task", "w", "h", "frames", "fps", "steps_run", "audio")
    result = tuple(row.get(key) for key in keys)
    if kind == "image_benchmark":
        result += ((row.get("effective") or {}).get("steps_run"),)
    return result


def plan_comparison(captures):
    first, repeat, candidate = captures
    kind = first.record["kind"]
    reference = first.record
    ids = {capture.record["evidence_id"] for capture in captures}
    if len(ids) != len(captures):
        raise ValueError("Give separate captures for the reference, repeat and candidate")
    for capture in (repeat, candidate):
        record = capture.record
        if record["kind"] != kind or model_id(record) != model_id(reference):
            raise ValueError("All captures must use the same media type and model checkpoint")
        if workload_id(record) != workload_id(reference):
            raise ValueError("The captures use different fixture sets")
    identity = reference["identity"]
    other = repeat.record["identity"]
    if identity["model"] != other["model"] or any(
        identity["engine"].get(key) != other["engine"].get(key) for key in ("version", "commit", "flags")
    ) or identity["gpu"] != other["gpu"]:
        raise ValueError("The reference repeat must use the same engine build, format and hardware")
    output = []
    for key in sorted(set().union(*(arm.samples for arm in captures))):
        samples = tuple(arm.samples.get(key) for arm in captures)
        available = all(sample and sample.output for sample in samples)
        inputs = [requested_input(sample) for sample in samples if sample and sample.output]
        matched = available and inputs[0] is not None and inputs.count(inputs[0]) == len(samples)
        comparable = matched and len({shape(sample.request, kind) for sample in samples}) == 1
        output.append((key, samples, matched, comparable))
    return kind, output


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")


def run_command(command, timeout, env=None):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    if result.returncode:
        raise ValueError(result.stderr.strip() or result.stdout.strip() or f"Command exited {result.returncode}")
    return result.stdout


def stage_scoring(output, pairs, kind):
    for label in LABELS:
        (output / "scoring" / "outputs" / label).mkdir(parents=True)
    for number, (key, samples, _, comparable) in enumerate(pairs):
        if not comparable:
            continue
        case, round_number, _ = key
        relative = Path(f"r{round_number}") / case
        for label, sample in zip(LABELS, samples):
            target = output / "scoring" / "outputs" / label / f"{relative}.mkv"
            target.parent.mkdir(parents=True, exist_ok=True)
            if kind == "image_benchmark":
                # FFV1 in RGB preserves the decoded image without YUV subsampling.
                run_command(["ffmpeg", "-v", "error", "-nostdin", "-i", str(sample.output),
                             "-frames:v", "1", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(target)], 120)
            else:
                retained = output / label / f"{number:05d}{sample.output.suffix}"
                link = target.parent / f"{case}{sample.output.suffix}"
                try:
                    os.link(retained, link)
                except OSError:
                    shutil.copyfile(retained, link)
            write_json(output / "scoring" / "inputs" / label / f"{relative}.json", requested_input(sample))


def score(output, pairs, kind, metrics_python, policy_args, model):
    if not any(comparable for _, _, _, comparable in pairs):
        return {"verdict": "UNPROVEN", "error": "No complete, matched output pairs"}
    try:
        stage_scoring(output, pairs, kind)
        base = output / "scoring" / "outputs"
        command = ["uvx", "--from", f"git+https://github.com/KittenML/inferencekit.git@{INFERENCEKIT_COMMIT}",
                   "inferencekit", "quality", "clip", "--reference", str(base / "reference"),
                   "--reference-repeat", str(base / "repeat"), "--outputs", str(base / "candidate"),
                   "--model", model, "--python", metrics_python, "--run-dir", str(output / "scoring"),
                   *policy_args]
        store = output / "scoring" / "records"
        run_command(command, 14700, {**os.environ, "INFERENCEKIT_RUNS_DIR": str(store)})
        result = json.loads((output / "scoring" / "quality" / "clip_score.json").read_text())
        evidence, = store.glob("*/evidence.json")
        result["record"] = evidence.relative_to(output).as_posix()
        result["frame_metrics"] = evidence.with_name("clip_metrics.jsonl").relative_to(output).as_posix()
        return result
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {"verdict": "UNPROVEN", "error": str(error)}


def motion(path):
    # Supplemental diagnostic over decoded consecutive frames. YDIF is mean absolute luma change.
    log = run_command(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an",
                       "-vf", "signalstats,metadata=print:key=lavfi.signalstats.YDIF:file=-",
                       "-f", "null", "-"], 300)
    values = [float(line.split("=", 1)[1]) for line in log.splitlines()
              if line.startswith("lavfi.signalstats.YDIF=")][1:]
    if not values:
        raise ValueError("No adjacent decoded frame pairs")
    return {"luma_delta": values, "mean_luma_delta": statistics.mean(values),
            "zero_delta_frames": values.count(0)}


def clip_screen(revision):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    checkpoint = "openai/clip-vit-base-patch32"
    options = {"revision": revision, "local_files_only": True}
    processor = CLIPProcessor.from_pretrained(checkpoint, **options)
    network = CLIPModel.from_pretrained(checkpoint, **options).eval()

    def measure(path, prompt, video):
        from PIL import Image

        if video:
            import av

            frames = []
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                if not stream.frames:
                    raise ValueError("CLIP screening needs a known video frame count")
                indices = {round(i * (stream.frames - 1) / 7) for i in range(8)}
                for index, frame in enumerate(container.decode(stream)):
                    if index in indices:
                        frames.append(frame.to_image().convert("RGB"))
                if len(frames) != len(indices):
                    raise ValueError("Decoded frames do not match the video header")
        else:
            with Image.open(path) as image:
                frames = [image.convert("RGB")]
        inputs = processor(text=[prompt], images=frames, return_tensors="pt", truncation=True)
        with torch.inference_mode():
            result = network(**inputs)
            similarities = torch.nn.functional.cosine_similarity(result.image_embeds, result.text_embeds).tolist()
        return {"checkpoint": checkpoint, "revision": revision, "cosine": similarities,
                "mean_cosine": statistics.mean(similarities)}

    return measure


def quality_policy(args, record):
    if args.policy is None:
        return [], None
    policies = json.loads(args.policy.read_text())
    if not isinstance(policies, dict):
        raise ValueError("Model policies must be a JSON object")
    policy = policies.get(model_id(record)[0], {}).get(args.track)
    if policy is None:
        return [], None
    for value in (*policy.get("budget", {}).values(), *policy.get("margins", {}).values(),
                  policy.get("motion_margin", 0)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("Policy bounds must be finite nonnegative numbers")
    if args.track == "precision":
        budget = policy["budget"]
        if set(budget) != {"psnr_db_min", "ssim_min", "lpips_max"}:
            raise ValueError("Precision policy needs all three InferenceKit quality budgets")
        command = ["--fidelity", "lossy", "--budget", json.dumps(budget)]
        if args.review:
            command += ["--spot-check", str(args.review.resolve())]
    else:
        margins = policy["margins"]
        command = [arg for name in ("psnr_db", "ssim", "lpips")
                   for arg in (f"--margin-{name.replace('_', '-')}", str(margins[name]))]
    return command, policy


def report(captures, output, args):
    kind, pairs = plan_comparison(captures)
    semantic = None
    semantic_error = None
    if args.clip_revision:
        try:
            semantic = clip_screen(args.clip_revision)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            semantic_error = str(error)
    _, tag = MEDIA[kind]
    record = captures[0].record
    model = model_id(record)[0]
    candidate_id = captures[-1].record["evidence_id"]
    policy_args, policy = quality_policy(args, record)
    review = json.loads(args.review.read_text()) if args.review else {}
    gates = json.loads(args.candidate_gates.read_text()) if args.candidate_gates else None
    if not isinstance(review, dict):
        raise ValueError("Review must be a JSON object")
    if args.candidate_gates and (not isinstance(gates, dict) or kind != "clip_benchmark"
                                 or gates.get("kind") != "clip_gates"
                                 or gates.get("data", {}).get("bench_evidence") != candidate_id):
        raise ValueError("Clip gates must name this candidate's benchmark evidence ID")
    combined_keys = {f"r{key[1]}/{key[0]}" for key, _, _, comparable in pairs if comparable}
    review_keys = review.get("clips")
    review_bound = (review.get("candidate_evidence_id") == candidate_id
                    and review.get("reference_evidence_id") == record["evidence_id"]
                    and all(isinstance(review.get(field), str) and review[field].strip() for field in ("reviewer", "date"))
                    and isinstance(review_keys, list) and bool(review_keys)
                    and all(isinstance(key, str) and key in combined_keys for key in review_keys))
    if args.review and not review_bound:
        raise ValueError("Review must name both evidence IDs, reviewer, date and matched clip keys")
    output.mkdir()
    for arm, label in zip(captures, LABELS):
        (output / label).mkdir()
        (output / label / "evidence.json").write_text(json.dumps(arm.record, indent=2) + "\n")
    items = []
    for number, (key, samples, matched, comparable) in enumerate(pairs):
        prompt = next((sample.body.get("prompt") for sample in samples if sample and isinstance(sample.body, dict)),
                      None)
        example = {"case": key[0], "round": key[1], "seed": key[2], "prompt": prompt,
                   "matched_request": bool(matched), "matched_shape": bool(comparable), "arms": {}}
        for label, sample in zip(LABELS, samples):
            if sample is None:
                example["arms"][label] = {"status": "NOT RUN", "error": "The capture has no request for this case and seed"}
                continue
            row = sample.request
            elapsed = row.get("e2e_ms")
            item = {"status": "completed" if row.get("ok") else "failed",
                    "error": row.get("error") or sample.artifact_error,
                    "timing": "observed" if elapsed is not None else "NOT RUN",
                    "elapsed_ms": elapsed,
                    "effective": row.get("effective") or {
                        key: row[key] for key in ("dtype", "steps_run", "w", "h", "frames", "fps")
                        if row.get(key) is not None
                    }}
            if elapsed is None and row.get("t_send_ns") is not None and row.get("t_body_ns") is not None:
                item["body_ms"] = (row["t_body_ns"] - row["t_send_ns"]) / 1_000_000
            if elapsed is None and not item["error"]:
                item["error"] = "Capture recorded no elapsed time or error"
            if row.get("effective_mismatch"):
                item["effective_mismatch"] = row["effective_mismatch"]
            if sample.output:
                destination = output / label / f"{number:05d}{sample.output.suffix}"
                shutil.copyfile(sample.output, destination)
                item["output"] = destination.relative_to(output).as_posix()
                item["sha256"] = row["out_sha256"]
                if semantic and sample.body and sample.body.get("prompt"):
                    try:
                        item["clip_screen"] = semantic(destination, sample.body["prompt"], kind == "clip_benchmark")
                    except (OSError, RuntimeError, ValueError) as error:
                        item["clip_screen_error"] = str(error)
                if kind == "clip_benchmark":
                    try:
                        item["motion"] = motion(destination)
                    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                        item["motion_error"] = str(error)
            example["arms"][label] = item
        items.append(example)
    quality = score(output, pairs, kind, args.metrics_python, policy_args, model)
    engine_score = quality.get("engines", {}).get("candidate", {})
    scored = {(row["id"], row["round"]): row for row in engine_score.get("per_clip", [])}
    validity = [arm.record.get("data", {}).get("claim_validity", {}).get("violations", []) for arm in captures]
    gate_verdict = gates.get("data", {}).get("verdict") if gates else None
    # The pinned media benchmarks cannot bind a pre-capture policy to their records.
    failed = (bool(engine_score.get("shape_mismatch")) or review.get("verdict") == "not_acceptable"
              or gate_verdict == "FAIL" or bool(validity[-1]))
    missing = ["InferenceKit media captures lack a bound pre-capture quality policy"]
    if any(validity[:-1]):
        missing.append("InferenceKit reported a violation in the reference or its repeat")
    if kind == "clip_benchmark" and gate_verdict not in ("PASS", "FAIL"):
        missing.append("No passing InferenceKit clip gates for the candidate capture")
    if not policy:
        missing.append("No retrospective model policy supplied")
    if not review_bound or review.get("verdict") != "acceptable":
        missing.append("No accepted review for this candidate capture")
    reference_format = record["identity"]["model"]
    candidate_format = captures[-1].record["identity"]["model"]
    if args.track == "regression" and any(reference_format.get(key) != candidate_format.get(key)
                                           for key in ("id", "dtype", "quant")):
        missing.append("Regression comparisons require the same precision")
    if args.track == "regression":
        hardware = [(arm.record["identity"].get("gpu"), arm.record["identity"].get("cpu")) for arm in captures]
        if not any(hardware[0]) or any(item != hardware[0] for item in hardware[1:]):
            missing.append("Regression captures lack matching hardware evidence")
        if any(reference_format.get(key) in (None, "") for key in ("dtype", "quant")):
            missing.append("Regression captures lack a declared precision")
        if any(sample and sample.request.get("ok") and (
            (sample.request.get("effective") or {}).get("steps_run") if kind == "image_benchmark"
            else sample.request.get("steps_run")
        ) is None for _, samples, _, _ in pairs for sample in samples):
            missing.append("Regression captures lack effective step counts")
    if args.track == "precision" and (reference_format.get("dtype") not in ("bf16", "f16", "fp16")
                                      or reference_format.get("quant") not in ("none", "bf16", "f16", "fp16")):
        missing.append("Precision comparisons require an unquantized 16-bit reference")
    if not all(arm.record["identity"]["engine"].get("version") or arm.record["identity"]["engine"].get("commit")
               for arm in captures):
        missing.append("A capture has no engine build identity")
    if not model_id(record)[1]:
        missing.append("Capture has no model revision")
    if not pairs or not all(comparable for _, _, _, comparable in pairs):
        missing.append("Incomplete matched inputs or outputs")
    if kind == "clip_benchmark" and (not policy or "motion_margin" not in policy):
        missing.append("No retrospective video motion margin supplied")
    policy_failed = bool(policy and quality["verdict"] == "FAIL")
    for case in items:
        arms = case["arms"]
        candidate = arms["candidate"]
        case["metrics"] = scored.get((case["case"], case["round"]))
        case_failed = (candidate["status"] == "failed" or bool(candidate.get("effective_mismatch"))
                       or (case["matched_request"] and not case["matched_shape"]))
        case["quality_failure"] = case_failed
        failed |= case_failed
        if kind == "clip_benchmark" and case["matched_shape"]:
            motion_rows = [arms[label].get("motion") for label in LABELS]
            if all(motion_rows):
                ref, repeat, result = (row["luma_delta"] for row in motion_rows)
                if len(ref) == len(repeat) == len(result):
                    distance = statistics.mean(abs(a - b) for a, b in zip(ref, result))
                    floor = statistics.mean(abs(a - b) for a, b in zip(ref, repeat))
                    case["motion_delta_from_reference"] = distance
                    case["motion_repeat_floor"] = floor
                    if policy and "motion_margin" in policy:
                        case["retrospective_motion_exceeded"] = distance > floor + policy["motion_margin"]
                        policy_failed |= case["retrospective_motion_exceeded"]
                    case_failed |= any(ref) and any(repeat) and not any(result)
                else:
                    case_failed = True
                case["quality_failure"] = case_failed
                failed |= case_failed
            else:
                missing.append("Some clips lack decoded motion measurements")
    observed = "FAIL" if failed or policy_failed else quality["verdict"]
    release = "UNPROVEN"
    identities = {label: capture.record["identity"] for label, capture in zip(LABELS, captures)}
    comparison = {"model": model, "kind": kind, "track": args.track, "quality": observed, "release_decision": release,
                  "captures": identities,
                  "inferencekit_commit": INFERENCEKIT_COMMIT, "inferencekit_quality": quality,
                  "missing": sorted(set(missing)), "policy": policy, "review": review or None,
                  "candidate_gates": gates, "capture_violations": dict(zip(LABELS, validity)),
                  "semantic_screen_error": semantic_error, "cases": items}
    write_json(output / "comparison.json", comparison)
    escaped = html.escape
    display_arms = {}
    for (label, identity), capture in zip(identities.items(), captures):
        model_info = identity["model"]
        precision = " / ".join(v for v in (model_info.get("dtype"), model_info.get("quant")) if v and v != "none")
        if not precision and ":" in model_info["id"]:
            precision = model_info["id"].split(":", 1)[1]
        if not precision:
            reported = {sample.request["dtype"] for sample in capture.samples.values() if sample.request.get("dtype")}
            if len(reported) == 1:
                precision = reported.pop()
        display_arms[label] = escaped(f"{label} ({precision})" if precision else label)
    blocks = []
    for case in items:
        cells = []
        for label, item in case["arms"].items():
            duration = item.get("elapsed_ms")
            time_text = f"{duration / 1000:.3f} s" if isinstance(duration, (int, float)) else "completion timing NOT RUN"
            if item.get("body_ms") is not None:
                time_text += f' · response body {item["body_ms"] / 1000:.3f} s'
            if label == "candidate" and (case["quality_failure"] or case.get("retrospective_motion_exceeded")):
                time_text += " · quality FAIL"
            media = ""
            if item.get("output"):
                src = escaped(item["output"])
                media = f'<img src="{src}" alt="Generated result">' if tag == "img" else f'<video src="{src}" controls muted preload="metadata"></video>'
            motion_values = item.get("motion")
            semantic_values = item.get("clip_screen")
            if motion_values:
                time_text += f' · luma change {motion_values["mean_luma_delta"]:.2f}'
            if semantic_values:
                time_text += f' · CLIP cosine {semantic_values["mean_cosine"]:.3f}'
            error = escaped(str(item.get("error") or ", ".join(item.get("effective_mismatch", []))))
            cells.append(f'<figure>{media}<figcaption>{display_arms[label]} · {item["status"]} · {time_text} {error}</figcaption></figure>')
        title = escaped(f'{case["case"]} · round {case["round"]} · seed {case["seed"]}')
        metrics = case.get("metrics") or {}
        metric_text = " · ".join(f"{name} {metrics[name]:.4g}" for name in ("psnr_db", "ssim", "lpips")
                                 if metrics.get(name) is not None)
        caption = escaped(case["prompt"] or "")
        blocks.append(f'<section><h2>{title}</h2><p>{caption}</p><p>{metric_text}</p><div>{"".join(cells)}</div></section>')
    title = escaped(comparison["model"])
    messages = comparison["missing"] + [f"InferenceKit capture violation: {reason}" for reason in validity[-1]]
    if gate_verdict == "FAIL":
        messages.append("InferenceKit clip gates failed")
    if semantic_error:
        messages.append("The optional CLIP screen could not run. See comparison details.")
    findings = "".join(f"<li>{escaped(reason)}</li>" for reason in messages)
    if quality.get("error"):
        findings += f'<li>{escaped(quality["error"])}</li>'
    diagnostics = f"<ul>{findings}</ul>" if findings else ""
    evidence_link = ""
    if quality.get("frame_metrics"):
        evidence_link = f' · <a href="{escaped(quality["frame_metrics"])}">Frame metrics</a>'
    (output / "index.html").write_text(f"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title} output comparison</title>
<style>
body {{ font: 16px system-ui; margin: 2rem auto; max-width: 74rem; padding: 0 1rem; }}
section {{ border-block-start: 1px solid #888; }}
section div {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(16rem, 100%), 1fr)); gap: 1rem; }}
figure {{ margin: 0 0 1rem; overflow-wrap: anywhere; }}
img, video {{ width: 100%; height: auto; }}
</style>
<h1>{title} output comparison</h1>
<p>Observed quality {observed}. Release decision {release}. Request timings come from InferenceKit.</p>
<p><a href="comparison.json">Comparison details</a>{evidence_link}</p>
{diagnostics}
{"".join(blocks)}
</html>
""")
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="Reference InferenceKit evidence.json")
    parser.add_argument("--repeat", required=True, type=Path, help="A second reference capture with the same seeds")
    parser.add_argument("--candidate", required=True, type=Path, help="Candidate InferenceKit evidence.json")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the comparison")
    parser.add_argument("--track", choices=("regression", "precision"), default="regression")
    parser.add_argument("--metrics-python", required=True, help="Python with PyAV, NumPy, Torch and LPIPS")
    parser.add_argument("--policy", type=Path, help="Versioned per-model quality budgets or margins")
    parser.add_argument("--candidate-gates", type=Path, help="InferenceKit clip gates evidence for the candidate")
    parser.add_argument("--review", type=Path, help="Human spot check tagged with reference and candidate evidence IDs")
    parser.add_argument("--clip-revision", help="Optional pinned, locally cached CLIP checkpoint SHA")
    args = parser.parse_args()
    if args.clip_revision and not re.fullmatch(r"[a-f0-9]{40}", args.clip_revision):
        parser.error("--clip-revision needs an exact 40-character checkpoint SHA")
    try:
        captures = tuple(load_capture(path) for path in (args.reference, args.repeat, args.candidate))
        verdict = report(captures, args.output.resolve(), args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Observed quality {verdict} · release decision UNPROVEN · {args.output / 'index.html'}")
    parser.exit(2 if verdict == "FAIL" else 3)


if __name__ == "__main__":
    main()
