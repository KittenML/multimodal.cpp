"""Read the benchmarked Kyutai checkpoint and its licensed Expresso conditioning."""

import json

MODEL = "kyutai/tts-1.6b-en_fr"
MODEL_REVISION = "f65439609986c392cb12df63938abcc550c3fb15"
CODE_REVISION = "e6a55d2722a65870ef52a6c9f6ecfc0e90f38362"
VOICE = "expresso/ex03-ex01_happy_001_channel1_334s.wav"
FIXED = {"voice": VOICE, "n_q": 32, "temperature": 0.6, "cfg_coef": 2.0, "padding_between": 1,
         "initial_padding": 2, "max_padding": 8, "final_padding": 4, "padding_bonus": 0.0}


def load(assets, device, dtype):
    import torch
    from moshi.models import loaders
    from moshi.models.tts import TTSModel

    model_dir = assets / "model"
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    info = loaders.CheckpointInfo.from_hf_repo(
        MODEL, revision=MODEL_REVISION, config_path=str(model_dir / "config.json"),
        moshi_weights=str(model_dir / config["moshi_name"]), mimi_weights=str(model_dir / config["mimi_name"]),
        tokenizer=str(model_dir / config["tokenizer_name"]))
    tts = TTSModel.from_checkpoint_info(
        info, n_q=FIXED["n_q"], temp=FIXED["temperature"], device=device, dtype=getattr(torch, dtype),
        initial_padding=FIXED["initial_padding"], max_padding=FIXED["max_padding"],
        final_padding=FIXED["final_padding"], padding_bonus=FIXED["padding_bonus"])
    if not tts.valid_cfg_conditionings:
        raise ValueError("expected the CFG-distilled Kyutai checkpoint")
    voice_file = VOICE + tts.voice_suffix
    condition = tts.make_condition_attributes([assets / "voices" / voice_file], cfg_coef=FIXED["cfg_coef"])
    pins = {**FIXED, "model": MODEL, "model_revision": MODEL_REVISION, "code_revision": CODE_REVISION,
            "model_file": config["moshi_name"], "mimi_file": config["mimi_name"],
            "tokenizer_file": config["tokenizer_name"], "voice_file": voice_file}
    return tts, condition, pins
