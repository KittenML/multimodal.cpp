#!/usr/bin/env python3
"""Download pinned weights and prepare a Multimodal.cpp model pack."""

import argparse
from array import array
from ctypes import CDLL
from fnmatch import fnmatchcase
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import wave
from zipfile import BadZipFile, ZipFile

from convert_qwen_image_gguf import COMPONENTS as QWEN_IMAGE_SOURCES, convert_pack as convert_qwen_image
from ready_gguf import (clean_up_downloads_on_termination, fetch_gguf, fetch_ready_pack, ready_pack_available,
                        run_pack_command, sha256)


ROOT = Path(__file__).resolve().parents[1]
KOKORO_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
KOKORO_FILES = {
    "config.json": "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
    "kokoro-v1_0.pth": "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4",
    "voices/af_alloy.pt": "6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3",
    "voices/af_aoede.pt": "c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4",
    "voices/af_bella.pt": "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6",
    "voices/af_heart.pt": "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff",
    "voices/af_jessica.pt": "cdfdccb8cc975aa34ee6b89642963b0064237675de0e41a30ae64cc958dd4e87",
    "voices/af_kore.pt": "8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d",
    "voices/af_nicole.pt": "c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da",
    "voices/af_nova.pt": "e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2",
    "voices/af_river.pt": "e149459bd9c084416b74756b9bd3418256a8b839088abb07d463730c369dab8f",
    "voices/af_sarah.pt": "49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9",
    "voices/af_sky.pt": "c799548aed06e0cb0d655a85a01b48e7f10484d71663f9a3045a5b9362e8512c",
    "voices/am_adam.pt": "ced7e284aba12472891be1da3ab34db84cc05cc02b5889535796dbf2d8b0cb34",
    "voices/am_echo.pt": "8bcfdc852bc985fb45c396c561e571ffb9183930071f962f1b50df5c97b161e8",
    "voices/am_eric.pt": "ada66f0eefff34ec921b1d7474d7ac8bec00cd863c170f1c534916e9b8212aae",
    "voices/am_fenrir.pt": "98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a",
    "voices/am_liam.pt": "c82550757ddb31308b97f30040dda8c2d609a9e2de6135848d0a948368138518",
    "voices/am_michael.pt": "9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37",
    "voices/am_onyx.pt": "e8452be16cd0f6da7b4579eaf7b1e4506e92524882053d86d72b96b9a7fed584",
    "voices/am_puck.pt": "dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223",
    "voices/am_santa.pt": "7f2f7582fa2b1f160e90aafe6d0b442a685e773608b6667e545d743b073e97a7",
    "voices/bf_alice.pt": "d292651b6af6c0d81705c2580dcb4463fccc0ff7b8d618a471dbb4e45655b3f3",
    "voices/bf_emma.pt": "d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701",
    "voices/bf_isabella.pt": "cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd",
    "voices/bf_lily.pt": "6e09c2e481e2d53004d7e5ae7d3a325369e130a6f45c35a6002de75084be9285",
    "voices/bm_daniel.pt": "fc3fce4e9c12ed4dbc8fa9680cfe51ee190a96444ce7c3ad647549a30823fc5d",
    "voices/bm_fable.pt": "d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c",
    "voices/bm_george.pt": "f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b",
    "voices/bm_lewis.pt": "b5204750dcba01029d2ac9cec17aec3b20a6d64073c579d694a23cb40effbd0e",
    "voices/ef_dora.pt": "d9d69b0f8a2b87a345f269d89639f89dfbd1a6c9da0c498ae36dd34afcf35530",
    "voices/em_alex.pt": "5eac53f767c3f31a081918ba531969aea850bed18fe56419b804d642c6973431",
    "voices/em_santa.pt": "aa8620cb96cec705823efca0d956a63e158e09ad41aca934d354b7f0778f63cb",
    "voices/ff_siwis.pt": "8073bf2d2c4b9543a90f2f0fd2144de4ed157e2d4b79ddeb0d5123066171fbc9",
    "voices/hf_alpha.pt": "06906fe05746d13a79c5c01e21fd7233b05027221a933c9ada650f5aafc8f044",
    "voices/hf_beta.pt": "63c0a1a6272e98d43f4511bba40e30dd9c8ceaf5f39af869509b9f51a71c503e",
    "voices/hm_omega.pt": "b55f02a8e8483fffe0afa566e7d22ed8013acf47ad4f6bbee2795a840155703e",
    "voices/hm_psi.pt": "2f0f055cea4f1083f4ef127ece48d71606347f6557dbb961c0ca5740a2da485b",
    "voices/if_sara.pt": "6c0b253b955fe32f1a1a86006aebe83d050ea95afd0e7be15182f087deedbf55",
    "voices/im_nicola.pt": "234ed06648649f9bd874b37508ea17560b9c993ef85b4ddb3e3a71e062bd2c12",
    "voices/jf_alpha.pt": "1bf4c9dc69e45ee46183b071f4db766349aac5592acbcfeaf051018048a5d787",
    "voices/jf_gongitsune.pt": "1b171917f18f351e65f2bf9657700cd6bfec4e65589c297525b9cf3c20105770",
    "voices/jf_nezumi.pt": "d83f007a7f01783b77014561a7d493d327a0210e143440e91c9b697590d27661",
    "voices/jf_tebukuro.pt": "0d6917904438aec85f73a6fa1f7ac2be6481aae47c697834936930a91796c576",
    "voices/jm_kumo.pt": "98340afd68b1cee84fe0cd95528cfa6d4b39e416aa75a9df64049d52c8b55896",
    "voices/pf_dora.pt": "07e4ff987c5d5a8c3995efd15cc4f0db7c4c15e881b198d8ab7f67ecf51f5eb7",
    "voices/pm_alex.pt": "cf0ba8c573c2480fc54123683a35cf1e2ae130428e441eb91f9149bdb188a526",
    "voices/pm_santa.pt": "d42103169c5c872abbafb9129133af7e942bb9d272c3cc3b95c203e7d7198c29",
    "voices/zf_xiaobei.pt": "9b76be63dab4f4f96962030acc0126a9aee9728608fbbe115e2b58a2bd504df6",
    "voices/zf_xiaoni.pt": "95b49f169bf1640f4f43c25e13daa39f7b98d15d00823e83ef5c14b3ced59e49",
    "voices/zf_xiaoxiao.pt": "cfaf6f2ded1ee56f1ff94fcd2b0e6cdf32e5b794bdc05b44e7439d44aef5887c",
    "voices/zf_xiaoyi.pt": "b5235dbaeef85a4c613bf78af9a88ff63c25bac5f26ba77e36186d8b7ebf05e2",
    "voices/zm_yunjian.pt": "76cbf8bad35901d011d9628a2fdceb7b4f1f127e7a3269cb393b3941eb7fc417",
    "voices/zm_yunxi.pt": "dbe6e1ce7c3dbaf2f5667432947b638b1c6831ccbe154c4610dbcc44f431e27b",
    "voices/zm_yunxia.pt": "bb2b03b08e84d64e1214440ce3b624987fac177f2eeb5bab8571799a3d980acd",
    "voices/zm_yunyang.pt": "5238ac22e0c7f8b6cdd2eddd6e444b8a700b73c4674d9a047d59a94ff96379a2",
}
# The one Kokoro pack for every route: audio.cpp's converter at this commit writes it byte-for-byte reproducibly.
KOKORO_AUDIO_CPP_REVISION = "b913f2e4cfc731eb97712af5545d80f3dbd68cad"
KOKORO_GGUF_SHA256 = "7635b6b68cd29f94e5b3d37f37cfa7d4815c2b9c08790ef08878d2cf04d5c254"
KOKORO_READY_REVISION = "ba50abc17e08865958b1b80e88466820466da5ec"
KOKORO_MULTILINGUAL_REVISION = "38a29eedb822cc4f0c2309ded9b999e99605ec3f"
KOKORO_MULTILINGUAL_SHA256 = "b38debec32a5f027c1b00f92d90749fdd03ef19dfc206e2fc18340130331716f"
KOKORO_READY_HASHES = {
    "f32": KOKORO_GGUF_SHA256,
    "bf16": "359f6d84b2f66ae6540842635e14eb359084a300ef8e34967a66b1ba571544dc",
    "f16": "a9fc939e375d70ef3e78147a4f3ce4c2840ebc0a549a1710677635b2841bc2f2",
    "q4_k": "370ba3a14734bdf23b7559f804f4c179db6c79bfc9980c9fdee2a45e8880d8bd",
}
SANO_REVISION = "4a8194aa1dd958033ee449b3ad30c37e536b216e"
SANO_GGUF = {
    "gguf/amy/amy-f32.gguf": "d0e0a8dc2d2a1eab15e1093d3fcfe9cb3cad03e36a7e890487b75480312dcf2a",
    "gguf/amy/config.json": "f974432ca8bab93ea07abcee768c649a4e4ee0cfe1b1e88efa886e68702073a4",
}
INDIC_REVISION = "2a77d305038dfc502fd9464e7d028b90381976cb"
INDIC_NEMO_URL = "https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo"
INDIC_NEMO_SHA256 = "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426"
INDIC_NEMO_CODE_REVISION = "8dce88cf8e94963e2033c3137f7b9993b51db88a"
INDIC_READY_REVISION = "bb81828d8f80a7d4945319d9efcdb59bee4bc736"
INDIC_READY = {
    "q8_0": ("c33fa81e16d16cd30da6ab93620285d028972a7dcc34328fa0504c61207cbb8a",
             "ed500cefb79c6fb5cab64e86a03aa782e39080b77ea3b9f2d044a3dac47f4a19"),
    "q4_k": ("50b62ddc52dc351eb9ca117b42aeffe633dba8b436589f65672c120172833ec4",
             "04ac3c9120392c49280fd4907e154070e091ba89b938951a2a24d3908a9cc856"),
}
KYUTAI_REVISION = "f65439609986c392cb12df63938abcc550c3fb15"
MITHI_REVISION = "01716823f690fe90d986d2deeb2d52e589fbf157"
TURBO_REVISION = "749d1c1a46eb10492095d68fbcf55691ccf137cd"
BREEZE_REVISION = "3e28c5151381a722f1d8661b4118c298caa77aa4"
# Default Chatterbox Turbo pack: one Q8_0 GGUF for the GGML graph on every lane (repack of the publisher checkpoint,
# recipe: audio.cpp b913f2e docs/models/chatterbox_turbo.md).
TURBO_GGUF_REVISION = "b675fd209dec9444ad9fa3cdc9e70d66c0090cd3"
TURBO_GGUF = "Chatterbox-Turbo-GGUF/chatterbox-turbo-q8_0.gguf"
TURBO_GGUF_SHA256 = "acf02bed2b9ac94e271a01f556526818161a28009120f2337b9e8e10035c42b6"
TURBO_READY_REVISION = "9f37ca365adcd0ef36dfc9ce3321807f5bcd0ace"
TURBO_CLONE_REPO = "ResembleAI/chatterbox-turbo-ONNX"
TURBO_CLONE_REVISION = "d21799bd0354adb85e348b8a0442a8405110a2cf"
TURBO_CLONE_SIDECARS_REVISION = "1d30a169dbd03b7ac1587eb2b8372a9e943e1660"
TURBO_CLONE_GRAPHS = {name: f"onnx/{name}.onnx" for name in (
    "embed_tokens", "language_model", "speech_encoder", "conditional_decoder",
)}
TURBO_CLONE_FILES = ("tokenizer.json", "config.json", *TURBO_CLONE_GRAPHS.values(),
                     *(filename + "_data" for filename in TURBO_CLONE_GRAPHS.values()))
TURBO_CLONE_SIDECARS = ("default-conditionals.json", "perth_encoder.bin", "LICENSE.perth")
TURBO_READY_SHA256 = "1f3ba51a80101977c0825631cf86d7894a46a7228e2a257adf2a7fa990e9ce85"
VIENEU_REVISION = "61b85e3d937fbbacb387714180e8182823512523"
VIENEU_CODE_REVISION = "22dd2ef2a89bba24a77da6dbc84c75f7f4fda05b"
MOSS_CODEC_ONNX_REVISION = "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae"
MOSS_CODEC_REVISION = "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"
SEA_G2P_CODE_REVISION = "e825173f235d08ea19315b2b279fb11153b44cea"
WHISPER_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
WHISPER_CHECKPOINT_SHA = "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a"
WHISPER_READY = {
    "f32": ("21a6f76340ed7bc9b5cc4c67656aa3f9e0409868", "0d474349896d6b4f7fedf02a40ed7131e5d535f1c1fa359419d205c8930d76c6"),
    "f16": ("10281aa1cb7c06cc8cde806693f850e8a9faf177", "55e4611187255bd4b0721aa850e1b8805c28c7ab288510543d5ea9effedc97dc"),
    "q8_0": ("96e787bbf186d29883053659d4f44837999071d5", "e09925fddab7995f49addb9f4546de313aa76f079dbec8b7601830d4f0fdf497"),
    "q4_k": ("24cef3959e2a83cc12f94a599521f7f434171f87", "fa19f90d045063873640544e0ffb3f69a47e5a80ce1183327d6389970c971edc"),
}
WHISPER_CPP_REVISION = "d2c6f05a46dacf663e357bcf0ed40f542a72825d"
QWEN_ASR_REVISION = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
PARAKEET_REVISION = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
PARAKEET_GGUF = "parakeet-tdt-0.6b-v3.q8_0.gguf"
KYUTAI_VOICE = "expresso/ex03-ex01_happy_001_channel1_334s.wav"
WAN_WEIGHTS_REVISION = "5df3a4a3ed0628002308022198249dbbbd045d09"
WAN_TEXT_REVISION = "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7"
WAN_FILES = {
    "diffusion": "weights/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
    "vae": "weights/split_files/vae/wan2.2_vae.safetensors",
    "text_encoder": "text/umt5-xxl-encoder-Q8_0.gguf",
}
WAN_METAL_REVISION = "57437632ddd08bdcbd1508c866aa22e126ed51d2"
WAN_Q4_READY = {
    "dit.gguf": ("QuantStack/Wan2.2-TI2V-5B-GGUF", WAN_METAL_REVISION,
                 "Wan2.2-TI2V-5B-Q4_K_S.gguf", "ab4195ecd022e57455672771d8ec14c2589efc9ddd6b96c3578fbb326797bdbb"),
    "t5.gguf": ("city96/umt5-xxl-encoder-gguf", WAN_TEXT_REVISION,
                "umt5-xxl-encoder-Q4_K_S.gguf", "4a3176f32fd70c0a335b4419fcbf8c86cc875e23498c0fc06f5b4aa0930889e0"),
    "vae.gguf": ("calcuis/wan2-gguf", "0f4f25932c4bec0f8921a59a2dd899f6c556e6f8",
                 "pig_wan2_vae_fp32-f16.gguf", "c9380ebafb872cc7b5941afcf3a03e2c453ef62f76ba36028ffbd3fa75402904"),
}
WAN_READY_BF16_REVISION = "cae7739ee12ee0f6c22ce42cabfac0b802e3d1c9"
WAN_READY_BF16 = {
    "diffusion": ("dit.gguf", "cf7b3b88eef08c083d4e41dd8cd5c6596d628ad055292096f403eb6d421a9051"),
    "text_encoder": ("t5.gguf", "d553b0058970092b0a1d0894cb99c38998cadf930403a264b995a423088e7031"),
    "vae": ("vae.gguf", "617347c77e26e64b9e724967e9aab68607a83ae91d8b910775e47447236a6665"),
}
WAN_METAL_FILES = {
    "diffusion": "denoiser/Wan2.2-TI2V-5B-Q4_K_S.gguf",
    "vae": WAN_FILES["vae"],
    "text_encoder": "text/umt5-xxl-encoder-Q4_K_S.gguf",
}
LTX_REVISION = "69ecadd4932572caf956135d41cbcdbd697aa442"
LTX_DIT_REVISION = "9a5c1bed3ff27b5e5d055fc04e3ae884381c2343"
LTX_TEXT_Q8_SHA256 = "54c951c6402984a51a40c7763e1c601dc989379c835b40e7b7a3d6cce7e7dfe9"
# Lossless BF16 repacks of the publisher VAEs (pinned sd-cli -M convert --type bf16), so the pack is GGUF only.
LTX_VAE_GGUF_SHA256 = {
    "ltx-2.5-video-vae-conv-bf16.gguf": "5d48ccbeba075ae09dfc688c93d68e62fdacec489e5e2cd32048330439b7f5c2",
    "ltx-2.5-audio-vae-bf16.gguf": "de40fdd982a2c9c732d3cde1199d8ad09d6d2cd9608899b500321104d6618f0d",
}
LTX_FILES = {
    "diffusion": "denoiser/dev/ltx-2.5-22b-dev-transformer-Q8_0.gguf",
    "text_encoder": "publisher/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "vae": "publisher/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "audio_vae": "publisher/vae/ltx-2.5-audio-vae-bf16.safetensors",
}
QWEN_IMAGE_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"
QWEN_IMAGE_READY_BF16_REVISION = "ef5fa6381752c0b411d98f92f4531074f106798f"
QWEN_IMAGE_READY_BF16 = {
    "transformer.gguf": "0e9df9d064f7d993da37f812be7019fd2253b84b834860d2e95ee4f57d5aa993",
    "text_encoder.gguf": "77524272f3145eb45402884c2a89a95effd38eb28accd799c61d300c00ae48d5",
    "vae.gguf": "fda6a18df5c913f827788dd14117b909acb95e7344b0ae68b1c4b1b007d10717",
    "processor/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "vae/config.json": "9785d527b278cb8b210e9f48a8028d92a4190968ce7e24c8fc85d9d1b82f6ba2",
}
QWEN_IMAGE_FILES = (
    "processor/tokenizer.json",
    "text_encoder/model.safetensors.index.json",
    *(f"text_encoder/model-{index:05d}-of-00004.safetensors" for index in range(1, 5)),
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    *(f"transformer/diffusion_pytorch_model-{index:05d}-of-00002.safetensors" for index in range(1, 3)),
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)
QWEN_IMAGE_DEVICES = {"cpu": "CPU", "cuda": "CUDA0", "rocm": "ROCm0"}
FLUX_DIT_REVISION = "57dfa91df2284f4985a4107c399d05d12e0f9b63"
FLUX_TEXT_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
FLUX_VAE_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
FLUX_PUP_REVISION = "a57899549f8f6f64c6c4d88db30827d496ff76d0"
FLUX_BF16_UPSTREAM = ("moonbox-dev/flux-3-image-klein-GGUF", "1a257bb8f2c2c6636798e760808dac34b32c5f39",
                      "flux-3-image-klein-BF16.gguf")
FLUX_F16_UPSTREAM = (*FLUX_BF16_UPSTREAM[:2], "flux-3-image-klein-F16.gguf")
FLUX_PUBLISHER = ("black-forest-labs/flux-3-image-klein", "3b767ff9b5261d71645e2ec49d87d298d955238d")
FLUX_FILES = {
    "diffusion": "denoiser/flux3-image-klein-Q8_0.gguf",
    "text": "text",
    "vae": "vae/vae/diffusion_pytorch_model.safetensors",
    "upsampler_prompts": "upsampler/system_prompts.json",
}
QWEN_TTS_NATIVE_REVISION = "b7ee2e8c7459c3bea99da23e3d178125a7d1713c"
QWEN_TTS_NATIVE_VARIANTS = {"qwen3-tts-base-native": "base", "qwen3-tts-custom-native": "customvoice"}
QWEN_TTS_PUBLISHER = {  # model -> (publisher repo, revision)
    "qwen3-tts-base": ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "5d83992436eae1d760afd27aff78a71d676296fc"),
    "qwen3-tts-custom": ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "85e237c12c027371202489a0ec509ded67b5e4b5"),
}
ASSET_SOURCES = {
    "qwen-image-2.1": [("", "Qwen/Qwen-Image-2.1", QWEN_IMAGE_REVISION, QWEN_IMAGE_FILES)],
    "wan": [
        ("weights", "Comfy-Org/Wan-2.2", WAN_WEIGHTS_REVISION,
         (WAN_FILES["diffusion"].removeprefix("weights/"), WAN_FILES["vae"].removeprefix("weights/"))),
        ("text", "city96/umt5-xxl-encoder-gguf", WAN_TEXT_REVISION,
         (WAN_FILES["text_encoder"].removeprefix("text/"),)),
    ],
    "wan-metal": [
        ("denoiser", "QuantStack/Wan2.2-TI2V-5B-GGUF", WAN_METAL_REVISION,
         (WAN_METAL_FILES["diffusion"].removeprefix("denoiser/"),)),
        ("weights", "Comfy-Org/Wan-2.2", WAN_WEIGHTS_REVISION,
         (WAN_METAL_FILES["vae"].removeprefix("weights/"),)),
        ("text", "city96/umt5-xxl-encoder-gguf", WAN_TEXT_REVISION,
         (WAN_METAL_FILES["text_encoder"].removeprefix("text/"),)),
    ],
    "ltx": [
        ("denoiser", "vantagewithai/LTX-2.5-GGUF", LTX_DIT_REVISION,
         (LTX_FILES["diffusion"].removeprefix("denoiser/"),)),
        ("publisher", "Lightricks/LTX-2.5", LTX_REVISION,
         tuple(LTX_FILES[part].removeprefix("publisher/") for part in ("text_encoder", "vae", "audio_vae"))),
    ],
    "flux": [
        ("denoiser", "leejet/flux-3-image-klein-GGUF", FLUX_DIT_REVISION,
         (FLUX_FILES["diffusion"].removeprefix("denoiser/"),)),
        ("text", "Qwen/Qwen3-VL-4B-Instruct", FLUX_TEXT_REVISION,
         ("tokenizer.json", "model.safetensors.index.json", "model-*.safetensors")),
        ("vae", "black-forest-labs/FLUX.2-klein-4B", FLUX_VAE_REVISION,
         (FLUX_FILES["vae"].removeprefix("vae/"),)),
        # Only the publisher's prompt-upsampler system prompts; the instruct text encoder does the upsampling.
        ("upsampler", "black-forest-labs/flux-3-image-klein-pup", FLUX_PUP_REVISION,
         (FLUX_FILES["upsampler_prompts"].removeprefix("upsampler/"),)),
    ],
    "kokoro": [("", "hexgrad/Kokoro-82M", KOKORO_REVISION, tuple(KOKORO_FILES))],
    "sano": [("", "ampixa/sanoTTS", SANO_REVISION, ("amy-en-1p46m/*", *SANO_GGUF))],
    "vieneu": [
        ("model", "pnnbao-ump/VieNeu-TTS-v3-Turbo", VIENEU_REVISION,
         ("config.json", "onnx_update/*", "update/*", "voices_v3_turbo.json", "gguf/*.gguf")),
        ("codec", "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX", MOSS_CODEC_ONNX_REVISION,
         ("*.onnx", "*.data", "*.onnx_data", "*.json")),
        ("codec-native", "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", MOSS_CODEC_REVISION,
         ("*.json", "*.safetensors", "*.py")),
    ],
    "turbo-native": [("", "ResembleAI/chatterbox-turbo", TURBO_REVISION,
                      ("*.safetensors", "*.json", "*.txt", "*.pt", "*.yaml"))],
    "turbo": [("", "audio-cpp/audio.cpp-gguf", TURBO_GGUF_REVISION, (TURBO_GGUF,))],
    "turbo-clone": [
        ("", TURBO_CLONE_REPO, TURBO_CLONE_REVISION, TURBO_CLONE_FILES),
        ("", "KittenML/Chatterbox-Turbo-GGUF", TURBO_CLONE_SIDECARS_REVISION,
         tuple(f"onnx-clone/{name}" for name in TURBO_CLONE_SIDECARS)),
    ],
    "qwen3-tts-base-publisher": [("", *QWEN_TTS_PUBLISHER["qwen3-tts-base"], ("*.json", "merges.txt", "*.safetensors"))],
    "qwen3-tts-custom-publisher": [("", *QWEN_TTS_PUBLISHER["qwen3-tts-custom"], ("*.json", "merges.txt", "*.safetensors"))],
    "breeze-native": [("", "BreezeBlue/Breeze-TTS-2", BREEZE_REVISION, ("*.json", "*.safetensors"))],
    "kyutai": [
        ("model", "kyutai/tts-1.6b-en_fr", KYUTAI_REVISION,
         ("config.json", "*.safetensors", "*.model")),
        ("voices", "kyutai/tts-voices", "323332d33f997de8394f24a193e1a76df720e01a",
         (KYUTAI_VOICE, KYUTAI_VOICE + ".*.safetensors")),
    ],
    "mithi": [("", "Oomni/mithi-v1-flash", MITHI_REVISION,
               ("*.json", "*.safetensors", "*.py", "requirements.txt", "LICENSE", "indic_encoder/*", "mithi_tts/*"))],
    "whisper": [("", "openai/whisper-large-v3-turbo", WHISPER_REVISION, ("*.safetensors", "*.json", "merges.txt"))],
    "indic": [("", "ai4bharat/indic-conformer-600m-multilingual", INDIC_REVISION, ("assets/*",))],
    "qwen3-asr": [("", "Qwen/Qwen3-ASR-0.6B", QWEN_ASR_REVISION, (
        "chat_template.json", "config.json", "generation_config.json", "merges.txt", "model.safetensors",
        "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
    ))],
    "parakeet": [("", "nvidia/parakeet-tdt-0.6b-v3", PARAKEET_REVISION, (PARAKEET_GGUF,))],
}
DEVICE_KIND = {"cpu": "cpu", "cuda": "cuda", "rocm": "hip", "metal": "metal", "vulkan": "vulkan"}
ASR_PRECISION_MODELS = {"qwen3-asr", "parakeet"}  # their packs come from tools/get_asr_model.py
PRECISION_RECIPES = {"kokoro", "turbo", "whisper", "indic", "breeze", "qwen3-tts-base", "qwen3-tts-custom",
                     "qwen3-tts-base-native", "qwen3-tts-custom-native", "flux", "qwen-image-2.1", "minimax-h3",
                     "wan", "ltx"}

# --precision: the weight type of the pack. Default (no flag) is each model's pack as shipped. f32, bf16 and f16 change
# the matmul weights; q8_0 and q4_k quantise them (2-D matrices only; norms, biases, convolutions and tables keep their
# type). A type the publisher or a pinned converter already ships is downloaded; the others are written from the
# nearest higher-precision source by tools/gguf_retype.py (the source is named in each recipe below).
PRECISIONS = ("f32", "bf16", "f16", "q8_0", "q4_k")
DTYPE_NAMES = {"f32": "fp32", "bf16": "bf16", "f16": "fp16", "q8_0": "q8_0", "q4_k": "q4_k"}
SD_TYPES = {"f32": "f32", "bf16": "bf16", "f16": "f16", "q8_0": "q8_0", "q4_k": "q4_K"}  # sd-cli / ed-convert --type
FLOAT_PRECISIONS = ("f32", "bf16", "f16")
RETYPE = Path(__file__).resolve().with_name("gguf_retype.py")
AUDIO_CPP_GGUF_REVISION = "6ce7ba8b319aa35d385a9481d69fc03de14ac72f"
CUSTOMVOICE_GGUF_REVISION = "ebba44113306dc996012876fda7ea0f0bd21b8f0"
H3_REVISION = "8ced60068623def5b74b4d10558117cb61d6482d"
LTX_TRANSFORMER = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
LTX_BF16_UPSTREAM = ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
                     "ltx-2.5-22b-dev-BF16.gguf")
# ggml-tts packs (audio.cpp GGUF, runtime family in the second field): model -> (repo, revision, directory, stem, shipped)
GGML_TTS_PACKS = {
    "breeze": ("audio-cpp/audio.cpp-gguf", AUDIO_CPP_GGUF_REVISION, "Breeze-TTS-2-GGUF", "breeze-tts-2",
               ("bf16", "q8_0", "q4_k")),
    "qwen3-tts-base": ("audio-cpp/audio.cpp-gguf", AUDIO_CPP_GGUF_REVISION, "Qwen3-TTS-12Hz-0.6B-Base-GGUF",
                       "qwen3-tts-12hz-0.6b-base", ("bf16", "q8_0")),
    "qwen3-tts-custom": ("estebanstifli/audio.cpp-gguf", CUSTOMVOICE_GGUF_REVISION,
                         "Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF", "qwen3-tts-12hz-0.6b-customvoice", ("bf16", "q8_0")),
}
GGML_TTS_DEFAULT = "q8_0"
READY_TTS_EXTRAS = {
    "omnivoice": (
        "audio-cpp/audio.cpp-gguf", "056144d2744697c9439bd32647279674dba0c964",
        "OmniVoice-GGUF/omnivoice-q8_0.gguf",
        "2f4be637278043c6842de5b85d681532030e9eb6ffe0f8b0e320f68238e3da8b", "q8_0",
    ),
    "drama": (
        "pentacoxian-dev/drama3-small-GGUF", "4a3078e885344bb9b24d511cec389d2726854d15",
        "drama3-small-IQ3_XXS.gguf",
        "97d773973d756141a65432b08de76fd4bedbb44e8b98805755130e02d7fe2561", "iq3_xxs",
    ),
}
GGML_TTS_HASHES = {
    "breeze": {
        "bf16": "5620623371e2011e9bb22389f12252d3969061adad139b3cdda6b1473a82a0d5",
        "q8_0": "b17b89b1c21107c44e8d556ab0a856d7acd06bdd0c914e68e0e57f6e33f555a3",
        "q4_k": "6d6cd66dc487c6843f8797e1e569ad0e3a2dc341e03e4be69330aae5c81920bd",
    },
    "qwen3-tts-base": {
        "bf16": "b730cd6dfe549d7afd2b4735f57558744d5118db11ba0f7b8d2d42278cc431c7",
        "q8_0": "c7d0e6c9485a25ae1f6a4c0796f0023230a0051c44cbd2bd05d73770f2cce637",
    },
    "qwen3-tts-custom": {
        "bf16": "c041b152d35ea5f6c107fae4319d04e04bada3b3d1b23ea8c3fc7cf90089196e",
        "q8_0": "7ab6102b0192cc140473334ff69eaabb862b78e3472ee824419092f21859416d",
    },
}
PUBLISHER_SPEC = {"turbo": "chatterbox_turbo.json", "breeze": "breeze_tts.json", "qwen3tts": "qwen3_tts.json"}

ASSET_SOURCES.update({
    model: [("", "Serveurperso/Qwen3-TTS-GGUF", QWEN_TTS_NATIVE_REVISION,
             tuple(f"{component}-{precision}.gguf"
                   for component in (f"qwen-talker-0.6b-{variant}", "qwen-tokenizer-12hz")
                   for precision in ("F32", "BF16", "Q8_0", "Q4_K_M")))]
    for model, variant in QWEN_TTS_NATIVE_VARIANTS.items()
})

ASSET_SOURCES.update({
    model: [("", repo, revision, tuple(f"{directory}/{stem}-{kind}.gguf" for kind in shipped))]
    for model, (repo, revision, directory, stem, shipped) in GGML_TTS_PACKS.items()
})
ASSET_SOURCES.update({
    model: [("", repository, revision, (remote_file,))]
    for model, (repository, revision, remote_file, _, _) in READY_TTS_EXTRAS.items()
})
ASSET_SOURCES["minimax-h3"] = [("", "MiniMaxAI/MiniMax-H3-Image", H3_REVISION, (
    "model_index.json", "tokenizer/tokenizer.json", "text_encoder/config.json", "text_encoder/*.safetensors",
    "text_encoder/model.safetensors.index.json", "transformer_diffusers/config.json",
    "transformer_diffusers/*.safetensors", "transformer_diffusers/diffusion_pytorch_model.safetensors.index.json",
    "vae_diffusers/config.json", "vae_diffusers/diffusion_pytorch_model.safetensors"))]

# Sources of the --precision packs of the media models (kept out of the model list; fetch_snapshot finds them here).
PRECISION_SOURCES = {}
WAN_QUANTSTACK = {"q8_0": "Wan2.2-TI2V-5B-Q8_0.gguf", "q4_k": "Wan2.2-TI2V-5B-Q4_K_S.gguf"}
WAN_TEXT = {"f32": "F32", "bf16": "F32", "f16": "F16", "q8_0": "Q8_0", "q4_k": "Q4_K_S"}  # bf16 is retyped from F32
FLUX_DENOISER = {"q8_0": "flux3-image-klein-Q8_0.gguf", "q4_k": "flux3-image-klein-Q4_K.gguf"}
LTX_DENOISER = {"q8_0": "dev/ltx-2.5-22b-dev-transformer-Q8_0.gguf", "q4_k": "dev/ltx-2.5-22b-dev-transformer-Q4_K_S.gguf"}
PRECISION_SOURCES["flux-bf16-upstream"] = [
    ("denoiser", *FLUX_BF16_UPSTREAM[:2], (FLUX_BF16_UPSTREAM[2],)), *ASSET_SOURCES["flux"][1:],
]
PRECISION_SOURCES["flux-f16-upstream"] = [
    ("denoiser", *FLUX_F16_UPSTREAM[:2], (FLUX_F16_UPSTREAM[2],)), *ASSET_SOURCES["flux"][1:],
]
PRECISION_SOURCES["flux-bf16-publisher"] = [
    ("denoiser", *FLUX_PUBLISHER, ("model.safetensors",)), *ASSET_SOURCES["flux"][1:],
]
PRECISION_SOURCES["ltx-bf16-upstream"] = [
    ("denoiser", *LTX_BF16_UPSTREAM[:2], (LTX_BF16_UPSTREAM[2],)),
    ("publisher", "Lightricks/LTX-2.5", LTX_REVISION,
     tuple(LTX_FILES[part].removeprefix("publisher/") for part in ("text_encoder", "vae", "audio_vae"))),
]
WAN_PUBLISHER = "Wan-AI/Wan2.2-TI2V-5B", "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"  # F32 DiT, original VAE (.pth)
WAN_DIFFUSERS = "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b8fff7315c768468a5333511427288870b2e9635"  # BF16 umT5
for _p in PRECISIONS:
    _float = _p in FLOAT_PRECISIONS
    if _p in ("f32", "bf16"):  # written from the publisher checkpoints, the ones the reference pipeline loads
        PRECISION_SOURCES[f"wan-{_p}"] = [
            ("weights", *WAN_PUBLISHER, ("diffusion_pytorch_model*", "Wan2.2_VAE.pth")),
            ("text", *WAN_DIFFUSERS, ("text_encoder/*",)),
        ]
    else:
        PRECISION_SOURCES[f"wan-{_p}"] = [
            ("weights", "Comfy-Org/Wan-2.2", WAN_WEIGHTS_REVISION,
             (WAN_FILES["vae"].removeprefix("weights/"),
              *((WAN_FILES["diffusion"].removeprefix("weights/"),) if _float else ()))),
            ("text", "city96/umt5-xxl-encoder-gguf", WAN_TEXT_REVISION, (f"umt5-xxl-encoder-{WAN_TEXT[_p]}.gguf",)),
            *(() if _float else (("denoiser", "QuantStack/Wan2.2-TI2V-5B-GGUF", WAN_METAL_REVISION, (WAN_QUANTSTACK[_p],)),)),
        ]
    PRECISION_SOURCES[f"flux-{_p}"] = [
        # The publisher's BF16 checkpoint is gated, so the float types are written from leejet's Q8_0 GGUF ("~").
        ("denoiser", "leejet/flux-3-image-klein-GGUF", FLUX_DIT_REVISION, (FLUX_DENOISER["q8_0" if _float else _p],)),
        *ASSET_SOURCES["flux"][1:],
    ]
    PRECISION_SOURCES[f"ltx-{_p}"] = [
        ("publisher", "Lightricks/LTX-2.5", LTX_REVISION,
         (*(tuple(LTX_FILES[part].removeprefix("publisher/") for part in ("text_encoder", "vae", "audio_vae"))),
          *((LTX_TRANSFORMER,) if _float else ()))),
        *(() if _float else (("denoiser", "vantagewithai/LTX-2.5-GGUF", LTX_DIT_REVISION, (LTX_DENOISER[_p],)),)),
    ]


def sources_for(model):
    return ASSET_SOURCES.get(model) or PRECISION_SOURCES[model]


def dtype_quant(precision):
    return DTYPE_NAMES[precision], precision if precision in ("q8_0", "q4_k") else "none"


def retype_gguf(state, source, name, precision, include=None, conv=None, like=None):
    """Writes `source` (a GGUF) at `precision` as `name` next to it, removes `source`, returns the new path."""
    python = env_python(state, "retype", "numpy==1.26.4", "gguf==0.19.0")
    target = source.with_name(name)
    partial = source.with_name(name + ".partial")
    run(python, RETYPE, source, partial, "--type", precision, *(("--include", include) if include else ()),
        *(("--conv", conv) if conv else ()), *(("--like", like) if like else ()))
    sidecar = source.with_name(source.name + ".sha256")  # the Kokoro plugin checks this file against the pack
    source.unlink()
    partial.rename(target)
    if sidecar.exists():
        sidecar.unlink()
        target.with_name(target.name + ".sha256").write_text(sha256(target) + "\n")
    return target


def download(repo, revision, files, destination):
    from huggingface_hub import hf_hub_download

    for filename, checksum in files.items():
        source = Path(hf_hub_download(repo, filename, revision=revision))
        if sha256(source) != checksum:
            raise ValueError(f"upstream checksum mismatch for {repo}/{filename}")
        destination_file = destination / filename
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination_file)


def download_assets(model, destination, patterns=None, directories=None):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile

    api = HfApi()
    sources = []
    for directory, repo, revision, selected in sources_for(model):
        if directories is not None:
            if directory not in directories:
                continue
            selected = directories[directory] or selected
        else:
            selected = patterns or selected
        upstream = api.list_repo_tree(repo, revision=revision, recursive=True)
        files = {}
        for item in upstream:
            if not isinstance(item, RepoFile) or not any(fnmatchcase(item.path, pattern) for pattern in selected):
                continue
            source = Path(hf_hub_download(repo, item.path, revision=revision))
            size = source.stat().st_size
            if size != item.size:
                raise ValueError(f"upstream size mismatch for {repo}/{item.path}")
            checksum = sha256(source)
            if item.lfs is not None:
                verified = checksum == item.lfs.sha256
            else:
                git_blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
                with source.open("rb") as stream:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        git_blob.update(block)
                verified = git_blob.hexdigest() == item.blob_id
            if not verified:
                raise ValueError(f"upstream checksum mismatch for {repo}/{item.path}")
            target = destination / directory / item.path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            files[item.path] = checksum
        if not files:
            raise ValueError(f"no matching files in {repo} at {revision}")
        sources.append({"repository": repo, "revision": revision, "directory": directory, "files": files})
    (destination / "sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")


def run(*args, env=None):
    run_pack_command(args, cwd=ROOT, env=env)


def env_python(state, name, *packages, torch_backend=None, python_version="3.11"):
    if not shutil.which("uv"):
        raise ValueError("install uv to prepare model packs")
    state.mkdir(parents=True, exist_ok=True)
    env = state / name
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        run("uv", "venv", env, "--python", python_version)
    install = ["uv", "pip", "install", "--python", python]
    if torch_backend is not None:
        install.extend(("--torch-backend", torch_backend))
    run(*install, *packages)
    return python


def fetch_snapshot(state, model, assets):
    python = env_python(state, "hf", "huggingface-hub==0.36.0")
    run(python, Path(__file__).resolve(), "--download-assets", model, assets)


def rocm_export_device(python):
    # Pack preparation can run on CPU even when the serving binary uses HIP.
    return subprocess.check_output(
        [python, "-c", "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"],
        text=True,
    ).strip()


def fetch_source(url, revision, destination):
    run("git", "init", "-q", destination)
    run("git", "-C", destination, "fetch", "-q", "--depth=1", url, revision)
    run("git", "-C", destination, "checkout", "-q", "--detach", revision)


def write_config(pack, destination, backend, *, name, revision, dtype, quant="none", default_voice=None, options=None,
                 filename=None, plugin=None, lanes_json=None, mode=None, limits=None):
    if backend == "android":
        return
    model = {"name": name, "backend": "multimodal", "pack": str(destination / filename if filename else destination),
             "revision": revision, "dtype": dtype, "quant": quant}
    if default_voice is not None:
        model["default_voice"] = default_voice
    if options is not None:
        model["options"] = options
    if plugin is not None:
        model["plugin"] = plugin
    if mode is not None:
        model["mode"] = mode
    if limits is not None:
        model.update(limits)
    engine = {"device_kind": DEVICE_KIND[backend]}
    if lanes_json is not None:
        engine["lanes_json"] = str(destination / lanes_json)
    config = {"engines": {"default": engine}, "models": [model]}
    (pack / "server.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def write_kokoro_config(pack, destination, backend, filename, precision):
    dtype, quant = dtype_quant(precision)
    desktop_neon = backend == "cpu" and sys.platform == "darwin" and platform.machine() == "arm64"
    options = None
    if backend == "cpu" and sys.platform == "linux":
        cpus = len(os.sched_getaffinity(0))
        options = {"threads": min(8, cpus), "instances": min(4, cpus)}
    # The hand-tuned GPU kernels compute several requests in one batch.
    limits = {"max_inflight": 16} if backend in ("cuda", "rocm") else None
    write_config(pack, destination, backend, name="kokoro", revision=KOKORO_REVISION, dtype=dtype, quant=quant,
                 default_voice="af_heart", mode="desktop" if desktop_neon else None, options=options, filename=filename,
                 limits=limits)


def kokoro(backend, destination, precision=None, *, multilingual=False):
    state = destination.parents[1] / ".setup"
    language_deps = ("unidic==1.1.0", "espeakng-loader==0.2.4") if multilingual else ()
    python = env_python(state, "kokoro-gguf", "torch==2.8.0", "numpy==1.26.4", "huggingface-hub==0.36.0",
                        "gguf==0.19.0", "jieba==0.42.1", "pypinyin==0.55.0", "misaki==0.9.4", "cn2an==0.5.24",
                        "ordered-set==4.1.0", "fugashi==1.5.2", "jaconv==0.5.0", "mojimoji==0.0.13",
                        *language_deps,
                        torch_backend="cpu")  # zh/ja G2P tables are embedded; these pins give the checksummed bytes
    if multilingual:
        run(python, "-m", "unidic", "download")
    with tempfile.TemporaryDirectory(prefix=".kokoro-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack, converter = staging / "assets", staging / "pack", staging / "audio.cpp"
        run(python, Path(__file__).resolve(), "--download-kokoro", assets)
        fetch_source("https://github.com/0xShug0/audio.cpp.git", KOKORO_AUDIO_CPP_REVISION, converter)
        pack.mkdir()
        gguf = pack / "kokoro-f32.gguf"
        bundle_language_data = ("--multilingual",) if multilingual else ()
        run(python, ROOT / "models/kokoro/tools/kokoro_gguf.py", "--sdk", converter, "--publisher", assets, "--out", gguf,
            *bundle_language_data)
        expected = KOKORO_MULTILINGUAL_SHA256 if multilingual else KOKORO_GGUF_SHA256
        if sha256(gguf) != expected:
            raise ValueError("Kokoro GGUF checksum mismatch")
        if precision not in (None, "f32"):  # the converter writes F32; retype the other precisions
            gguf = retype_gguf(state, gguf, f"kokoro-{precision}.gguf", precision,
                               conv="f16" if precision == "f16" else "bf16")
        write_kokoro_config(pack, destination, backend, gguf.name, precision or "f32")
        pack.rename(destination)


def download_kokoro(backend, destination, precision, *, multilingual=False):
    filename = f"kokoro-{precision}.gguf"
    if precision == "q8_0":
        repository = "audio-cpp/audio.cpp-gguf"
        revision = "680397a54fcb7164b8bbcbb6c124b15f225f0806"
        source = "Kokoro-82M-GGUF/kokoro-82m-multilingual-q8_0.gguf"
        checksum = "c6864b5b66e94c83b94c45ad71f6cd1a445f25db19cfc0e59de28c694424ab18"
    elif multilingual:
        repository = "KittenML/Kokoro-82M-GGUF"
        revision = KOKORO_MULTILINGUAL_REVISION
        source = "kokoro-f32-multilingual.gguf"
        checksum = KOKORO_MULTILINGUAL_SHA256
    else:
        repository, revision, source = "KittenML/Kokoro-82M-GGUF", KOKORO_READY_REVISION, filename
        checksum = KOKORO_READY_HASHES[precision]
    with tempfile.TemporaryDirectory(prefix=".kokoro-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        pack.mkdir()
        fetch_gguf(repository, revision, source, pack / filename, checksum)
        (pack / f"{filename}.sha256").write_text(checksum + "\n", encoding="ascii")
        write_kokoro_config(pack, destination, backend, filename, precision)
        pack.rename(destination)


def sano(backend, destination):
    state = destination.parents[1] / ".setup"
    python = env_python(state, "sano", "huggingface-hub==0.36.0", "espeakng-loader==0.2.4")
    espeak = Path(subprocess.check_output(
        [python, "-c", "import espeakng_loader, pathlib; print(pathlib.Path(espeakng_loader.__file__).parent)"],
        text=True).strip())
    with tempfile.TemporaryDirectory(prefix=".sano-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack = staging / "assets", staging / "pack"
        if backend == "cuda":
            run(python, Path(__file__).resolve(), "--download-assets", "sano", assets, "amy-en-1p46m/*")
            run(python, ROOT / "models/sano/cuda/tools/convert_pack.py", "--package", assets / "amy-en-1p46m",
                "--output", pack)
        else:
            ready_files = {f"sano/{filename}": pack / Path(filename).name for filename in SANO_GGUF}
            if not fetch_ready_pack(ready_files):
                run(python, Path(__file__).resolve(), "--download-sano-gguf", assets)
                shutil.copytree(assets / "gguf/amy", pack)
        if backend != "android":
            if sys.platform == "win32":
                library = subprocess.check_output(
                    [python, "-c", "import espeakng_loader; print(espeakng_loader.get_library_path())"],
                    text=True).strip()
                shutil.copy2(library, pack / "libespeak-ng.dll")
            else:
                library = "libespeak-ng.dylib" if sys.platform == "darwin" else "libespeak-ng.so"
                shutil.copy2(espeak / library, pack)
        shutil.copytree(espeak / "espeak-ng-data", pack / "espeak-ng-data")
        if sys.platform != "win32":
            (pack / "espeak-ng-data/espeak-ng-data").symlink_to(".", target_is_directory=True)
        write_config(pack, destination, backend, name="sano", revision=SANO_REVISION, dtype="fp32", default_voice="amy")
        pack.rename(destination)


def prepare_indic_apple_native(python, pack, revision, public_nemo=False):
    indic = ROOT / "models/indic"
    run(python, indic / "cpu/tools/make_ptable.py", "--encoder", pack / "assets/encoder.onnx",
        "--out", pack / "assets/mm_encoder.onnx")
    index = [python, indic / "phone/tools/make_native_index.py", "--assets", pack, "--lang", "hi",
             "--revision", revision]
    if public_nemo:
        index.append("--public-nemo-ctc")
    run(*index)


def indic_pack(backend, destination):
    state = destination.parents[1] / ".setup"
    python = env_python(state, "indic", "huggingface-hub==0.36.0", "torch==2.5.1",
                        "numpy==1.26.4", "onnx==1.17.0", "onnxruntime==1.20.1", "soundfile==0.13.1",
                        torch_backend="cpu")
    with tempfile.TemporaryDirectory(prefix=".indic-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack = staging / "assets", staging / "pack"
        pack.mkdir()
        run(python, Path(__file__).resolve(), "--download-assets", "indic", assets)
        apple_cpu = backend == "cpu" and sys.platform == "darwin" and platform.machine() == "arm64"
        if apple_cpu:
            indic = ROOT / "models/indic"
            run(python, indic / "cpu/tools/prepare_pack.py", "--assets", assets, "--lang", "hi")
            prepare_indic_apple_native(python, assets, INDIC_REVISION)
            write_config(assets, destination, backend, name="indic-conformer", revision=INDIC_REVISION, dtype="fp32",
                         options={"language": "hi", "threads": 4})
            assets.rename(destination)
            return
        if backend in {"cpu", "android"}:
            prepare_indic_cpu(python, staging, assets, backend)
            write_config(assets, destination, backend, name="indic-conformer", revision=INDIC_REVISION, dtype="fp32")
            assets.rename(destination)
            return
        if backend == "cuda":
            filename = "indic.safetensors"
            run(python, ROOT / "models/indic/cuda/tools/export_pack.py", assets / "assets", pack / filename)
        else:
            filename = "indic.vcpk"
            run(python, ROOT / "models/indic/hip/tools/make_pack.py", assets, pack / filename)
        write_config(pack, destination, backend, name="indic-conformer", revision=INDIC_REVISION, dtype="fp32",
                     filename=filename, options={"default_language": "hi"})
        pack.rename(destination)


def fetch_indic_nemo(checkpoint):
    if os.name == "nt" and (curl := shutil.which("curl.exe")):
        run(curl, "-q", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
            "--retry", "3", "--output", checkpoint, INDIC_NEMO_URL)
    else:
        with urlopen(INDIC_NEMO_URL, timeout=60) as response, checkpoint.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    if sha256(checkpoint) != INDIC_NEMO_SHA256:
        raise ValueError("upstream checksum mismatch for the public IndicConformer NeMo checkpoint")


def indic_public_nemo_pack(destination):
    exporter = ROOT / "models/indic/cpu/tools"
    revision = "sha256-" + INDIC_NEMO_SHA256[:40]
    apple_cpu = sys.platform == "darwin" and platform.machine() == "arm64"
    with tempfile.TemporaryDirectory(prefix=".indic-nemo-", dir=destination.parent) as staging:
        staging = Path(staging)
        checkpoint = staging / "indicconformer_stt_multi_hybrid_rnnt_600m.nemo"
        fetch_indic_nemo(checkpoint)
        python = env_python(staging, "cpu-exporter", "torch==2.8.0", "torchaudio==2.8.0", "torchvision==0.23.0",
                            "Cython==3.0.12", "setuptools==78.1.0", "wheel==0.48.0",
                            torch_backend=None if apple_cpu else "cpu",
                            python_version="3.12")
        install = ("uv", "pip", "install", "--python", python)
        run(*install, "--requirement", exporter / "nemo-requirements.txt")
        run(*install, "--no-build-isolation", "youtokentome==1.0.6")
        nemo = staging / "nemo"
        fetch_source("https://github.com/AI4Bharat/NeMo.git", INDIC_NEMO_CODE_REVISION, nemo)
        run(*install, "--no-deps", nemo)

        pack = staging / "pack"
        pack.mkdir()
        provenance = pack / "source.json"
        provenance.write_text(json.dumps({
            "model": "AI4Bharat/IndicConformerASR", "revision": revision, "license": "MIT",
            "checkpoint": {"url": INDIC_NEMO_URL, "sha256": INDIC_NEMO_SHA256},
            "exporter": {"repository": "AI4Bharat/NeMo", "revision": INDIC_NEMO_CODE_REVISION},
        }, indent=2) + "\n", encoding="utf-8")
        run(python, exporter / "export_public_nemo.py", checkpoint, pack, provenance)
        if apple_cpu:
            run(*install, "onnxruntime==1.20.1")
            prepare_indic_apple_native(python, pack, revision, public_nemo=True)
            write_config(pack, destination, "cpu", name="indic-conformer-nemo-hi", plugin="indic-conformer",
                         revision=revision, dtype="fp32", options={"language": "hi", "threads": 4})
            pack.rename(destination)
            return

        options = {"encoder": "assets/encoder.onnx", "languages": "hi", "decoders": "ctc", "default_decoder": "ctc",
                   "threads": 3, "workers": 1, "ctc_fast": False, "frontend_split": False, "pin": "off", "spin": False}
        lanes = json.loads((ROOT / "config/lanes.json").read_text(encoding="utf-8"))
        for entry in lanes["entries"]:
            if entry["model"] == "indic-conformer" and entry["backend"] == "ort-cpu":
                entry["tier"] = "P"
                entry["options"] = options
        (pack / "lanes.json").write_text(json.dumps(lanes, indent=2) + "\n", encoding="utf-8")
        write_config(pack, destination, "cpu", name="indic-conformer-nemo-hi", plugin="indic-conformer",
                     revision=revision, dtype="fp32", lanes_json="lanes.json", mode="ort-cpu", options=options)
        pack.rename(destination)


def indic_gguf_pack(backend, destination, precision=None, *, convert=False):
    """One GGUF (all 22 languages, CTC + RNNT) from the public NeMo archive, for the ggml backend on every device."""
    revision = "sha256-" + INDIC_NEMO_SHA256[:40]
    with tempfile.TemporaryDirectory(prefix=".indic-gguf-", dir=destination.parent) as staging:
        staging = Path(staging)
        pack = staging / "pack"
        (pack / "vc_pack").mkdir(parents=True)
        precision = precision or "q8_0"
        dtype, quant = dtype_quant(precision)
        filename = f"indic-conformer-600m-{precision}.gguf"
        manifest_path = pack / "vc_pack/manifest.json"
        ready = {f"indic/{precision}/{filename}": pack / filename, f"indic/{precision}/manifest.json": manifest_path}
        if not convert and ready_pack_available(ready):
            fetch_ready_pack(ready)
        elif precision in INDIC_READY and not convert:
            checksum, manifest_checksum = INDIC_READY[precision]
            repository = "KittenML/IndicConformer-600M-GGUF"
            fetch_gguf(repository, INDIC_READY_REVISION, f"{precision}/{filename}", pack / filename, checksum)
            fetch_gguf(repository, INDIC_READY_REVISION, f"{precision}/manifest.json", manifest_path, manifest_checksum)
        else:
            checkpoint = staging / "indicconformer_stt_multi_hybrid_rnnt_600m.nemo"
            fetch_indic_nemo(checkpoint)
            python = env_python(staging, "gguf", "torch==2.8.0", "numpy==1.26.4", "pyyaml==6.0.3", "gguf==0.17.1",
                                torch_backend=None if sys.platform == "darwin" else "cpu", python_version="3.12")
            gguf = pack / "indic-conformer-600m-f32.gguf"
            run(python, ROOT / "models/indic/ggml/tools/convert_nemo_gguf.py", checkpoint, gguf)
            if precision != "f32":
                gguf = retype_gguf(staging, gguf, filename, precision)
            manifest = {"schema": "multimodal.indic.pack.v1", "revision": revision, "backend": "ggml", "precision": dtype,
                        "checkpoint": {"url": INDIC_NEMO_URL, "sha256": INDIC_NEMO_SHA256},
                        "files": {gguf.name: {"size": gguf.stat().st_size, "sha256": sha256(gguf)}}}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        write_config(pack, destination, "cpu" if backend == "android" else backend, name="indic-conformer",
                     plugin="indic-conformer", revision=revision, dtype=dtype, quant=quant,
                     options={"language": "hi", **({"gguf": filename} if precision != "f32" else {})})
        pack.rename(destination)


def prepare_indic_cpu(python, staging, assets, backend):
    # Exercise the dynamic shape checks in the exported encoder with several input lengths.
    probes = []
    for frames in (8000, 16000, 21319):
        probe = staging / f"probe-{frames}.wav"
        samples = array("h", (round(2000 * math.sin(2 * math.pi * 233 * i / 16000)) for i in range(frames)))
        if sys.byteorder == "big":
            samples.byteswap()
        with wave.open(str(probe), "wb") as audio:
            audio.setparams((1, 2, 16000, frames, "NONE", "not compressed"))
            audio.writeframes(samples.tobytes())
        probes.append(probe)
    indic = ROOT / "models/indic"
    run("env", f"VENDOR_PY={python}", f"TOOLS_PY={python}", "bash", indic / "cpu/tools/build_pack.sh", assets, *probes)
    if backend == "android":
        tools = indic / "phone/tools"
        run(python, tools / "relink_external.py", "--vendor", assets / "assets/encoder.onnx",
            "--model", assets / "vc_pack/encoder_vc.onnx", "--out-name", "mm_encoder.onnx")
        run(python, tools / "make_native_index.py", "--assets", assets, "--lang", "all")


def whisper(backend, destination, checkpoint_file=None, precision=None):
    state = destination.parents[1] / ".setup"
    python = env_python(state, "whisper", "openai-whisper==20250625", "torch==2.8.0", "numpy==1.26.4",
                        "gguf==0.17.1", torch_backend="cpu")
    with tempfile.TemporaryDirectory(prefix=".whisper-", dir=destination.parent) as staging:
        staging = Path(staging)
        pack = staging / "pack"
        pack.mkdir()
        if checkpoint_file is None:
            source = staging / "large-v3-turbo.pt"
            checkpoint_url = f"https://openaipublic.azureedge.net/main/whisper/models/{WHISPER_CHECKPOINT_SHA}/large-v3-turbo.pt"
            with urlopen(checkpoint_url, timeout=60) as response, source.open("wb") as target:
                shutil.copyfileobj(response, target)
        else:
            source = checkpoint_file.resolve(strict=True)
        if sha256(source) != WHISPER_CHECKPOINT_SHA:
            raise ValueError("upstream checksum mismatch for the Whisper checkpoint")
        # Every backend reads one GGUF: the whisper.cpp FP16 conversion, repacked losslessly (whisper_gguf.py verify).
        converter = staging / "whisper.cpp"
        fetch_source("https://github.com/ggml-org/whisper.cpp.git", WHISPER_CPP_REVISION, converter)
        package = subprocess.check_output(
            [python, "-c", "from pathlib import Path; import whisper; print(Path(whisper.__file__).resolve().parents[1])"],
            text=True).strip()
        legacy = staging / "legacy"
        legacy.mkdir()
        run(python, converter / "models/convert-pt-to-ggml.py", source, package, legacy)
        filename = "whisper-large-v3-turbo-f16.gguf"
        tool = ROOT / "models/whisper/ggml/tools/whisper_gguf.py"
        native = staging / "native"  # tokenizer and decoding metadata for the hand-written fast paths
        run(python, ROOT / "models/whisper/cuda/tools/convert.py", "--checkpoint", source, "--out", native)
        run(python, tool, "convert", legacy / "ggml-model.bin", pack / filename, native)
        run(python, tool, "verify", pack / filename, legacy / "ggml-model.bin")
        precision = precision or "f16"
        if precision != "f16":
            # Keep the token embedding at the pack's declared type, as whisper.cpp expects.
            filename = retype_gguf(staging, pack / filename, f"whisper-large-v3-turbo-{precision}.gguf", precision,
                                   include=r"^decoder\.token_embedding\.weight$").name
        write_whisper_config(pack, destination, backend, precision, filename)
        pack.rename(destination)


def write_whisper_config(pack, destination, backend, precision, filename):
    dtype, quant = dtype_quant(precision)
    if precision != "f32":
        dtype += "w+fp32" if backend in {"cpu", "android"} else "w+fp32acc"
    write_config(pack, destination, backend, name="whisper-turbo", revision=WHISPER_REVISION,
                 dtype=dtype, quant=quant, filename=filename)


def download_whisper(backend, destination, precision):
    filename = f"whisper-large-v3-turbo-{precision}.gguf"
    with tempfile.TemporaryDirectory(prefix=".whisper-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        pack.mkdir()
        if not fetch_ready_pack({f"whisper/{filename}": pack / filename}):
            revision, checksum = WHISPER_READY[precision]
            fetch_gguf("KittenML/whisper-large-v3-turbo-GGUF", revision, filename, pack / filename, checksum)
        write_whisper_config(pack, destination, backend, precision, filename)
        pack.rename(destination)


MITHI_FRONTEND_REQUIREMENTS = (
    "sentencepiece==0.2.1", "numpy==1.26.4", "misaki[en]==0.9.4",
    "espeakng-loader==0.2.4", "phonemizer-fork==3.3.2", "num2words==0.5.14",
    "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
)

NATIVE_X64_CPU_PACKS = {
    "vieneu": ("VieNeu-TTS-v3-Turbo-GGUF/cpu/vieneu-cpu.gguf", "vieneu-v3-turbo", VIENEU_REVISION,
               "fp32", "dynamic-int8-acoustic"),
    "kyutai": ("Kyutai-TTS-1.6B-GGUF/kyutai_pack.json", "kyutai", KYUTAI_REVISION,
               "bf16-storage+fp32", "none"),
    "mithi": ("Mithi-V1-Flash-GGUF/mithi-v1-flash-f32-data.zip", "mithi", MITHI_REVISION, "fp32", "none"),
}
# GGUF weights of a ready pack, downloaded next to the files of its zip
NATIVE_X64_CPU_WEIGHTS = {"mithi": ("Mithi-V1-Flash-GGUF/mithi-v1-flash-f32.gguf", "mithi-v1-flash-cpu.gguf")}  # repo path, name the engine loads


def download_native_x64_cpu(model, destination):
    filename, name, revision, dtype, quant = NATIVE_X64_CPU_PACKS[model]
    options = None
    voice = "0a67" if model == "kyutai" else None
    if model == "mithi":
        # The spaCy frontend imports curated-transformers, which still requires torch.jit.script.
        python = env_python(destination.parents[1] / ".setup", "mithi-cpu-runtime",
                            "torch==2.8.0", *MITHI_FRONTEND_REQUIREMENTS, torch_backend="cpu")  # misaki pulls torch
        options = {"assets": str(destination / "frontend/assets"), "helper_python": str(python)}
        voice = "charvi"
    with tempfile.TemporaryDirectory(prefix=f".{model}-", dir=destination.parent) as staging:
        staging = Path(staging)
        archive, pack = staging / "model.zip", staging / "pack"
        if model == "kyutai":  # the published files are the pack: the catalog's file list under its folder
            catalog = json.loads((ROOT / "models/catalog/kyutai.json").read_text(encoding="utf-8"))
            files = {name: pack / name.removeprefix("Kyutai-TTS-1.6B-GGUF/") for name in catalog["precisions"]["bf16"]["files"]}
        elif model == "vieneu":  # the published files are the pack: the catalog's CPU list, cpu/ flattened
            catalog = json.loads((ROOT / "models/catalog/vieneu-v3-turbo.json").read_text(encoding="utf-8"))
            files = {name: pack / name.removeprefix("VieNeu-TTS-v3-Turbo-GGUF/").removeprefix("cpu/")
                     for name in catalog["precisions"]["int8"]["files"]}
        else:
            files = {filename: archive}
        if not fetch_ready_pack(files):
            raise ValueError(f"the pinned {model} CPU pack is missing")
        if archive.is_file():
            with ZipFile(archive) as source:
                source.extractall(pack)
        if (weights := NATIVE_X64_CPU_WEIGHTS.get(model)) and not fetch_ready_pack({weights[0]: pack / weights[1]}):
            raise ValueError(f"the pinned {model} CPU weights are missing")
        write_config(pack, destination, "cpu", name=name, revision=revision, dtype=dtype, quant=quant,
                     default_voice=voice, options=options)
        pack.rename(destination)


def mithi(backend, destination):
    state = destination.parents[1] / ".setup"
    # The catalog starts the CPU front end from mithi-cpu-runtime, the environment the x64 pack above also uses.
    python = env_python(
        state, "mithi-cpu-runtime" if backend == "cpu" else f"mithi-{backend}", "torch==2.8.0", "transformers==5.4.0", "safetensors==0.7.0",
        "soundfile==0.13.1", *MITHI_FRONTEND_REQUIREMENTS,
        torch_backend="cu128" if backend == "cuda" else "cpu")
    with tempfile.TemporaryDirectory(prefix=".mithi-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack = staging / "assets", staging / "pack"
        fetch_snapshot(state, "mithi", assets)
        paths = {"cpu": "engine/tools/export_mithi_pack.py", "cuda": "cuda/tools/convert_pack.py",
                 "rocm": "hip/tools/export_pack.py", "android": "engine/tools/export_mithi_pack.py"}
        pack.mkdir()
        converter = ROOT / "models/mithi" / paths[backend]
        run(python, converter, "--assets", assets, "--out", pack / "mithi.vcmp" if backend == "cuda" else pack)
        if backend == "android":
            prepare_mithi_android(python, assets, pack)
            pack.rename(destination)
            return
        frontend = pack / "frontend"
        frontend.mkdir()
        shutil.copyfile(ROOT / "models/mithi/frontend/mithi_fe_helper.py", frontend / "mithi_fe_helper.py")
        frontend_assets = frontend / "assets"
        shutil.copytree(assets / "mithi_tts", frontend_assets / "mithi_tts",
                        ignore=shutil.ignore_patterns("__pycache__", "*.safetensors", "*.pt"))
        (frontend_assets / "indic_encoder").mkdir()
        for name in ("kokoro_config.json", "indic_encoder/spiece.model", "indic_encoder/old2new.npy", "LICENSE"):
            shutil.copyfile(assets / name, frontend_assets / name)
        write_config(pack, destination, backend, name="mithi", revision=MITHI_REVISION, dtype="fp32",
                     default_voice="charvi", options={"assets": str(destination / "frontend/assets"),
                                                        "helper_python": str(python)})
        pack.rename(destination)


def prepare_mithi_android(python, assets, pack):
    frontend = pack / "fe_assets"
    (frontend / "indic_encoder").mkdir(parents=True)
    shutil.copy2(assets / "mithi_tts/vocab.json", frontend / "vocab.json")
    for name in ("kokoro_config.json", "indic_encoder/spiece.model", "indic_encoder/old2new.npy"):
        shutil.copy2(assets / name, frontend / name)
    tools = ROOT / "models/mithi/phone/tools"
    tables = pack / "mithi_fe_data"
    run(python, tools / "export_fe_data.py", "--out", tables)
    run(python, tools / "export_maya_tables.py", "--assets", assets, "--out", tables)
    espeak = Path(subprocess.check_output(
        [python, "-c", "import espeakng_loader; print(espeakng_loader.get_data_path())"], text=True).strip())
    shutil.copytree(espeak, pack / "espeak-ng-data")
    shutil.copy2(assets / "LICENSE", pack / "LICENSE")


def audiocpp_gguf():
    """audio.cpp's GGUF writer and its model specs from the ggml-tts SDK (tools/build_ggml_tts_sdk.sh PREFIX)."""
    converter = shutil.which("audiocpp_gguf")
    if not converter:
        raise ValueError("put audiocpp_gguf from the ggml-tts SDK (tools/build_ggml_tts_sdk.sh PREFIX, PREFIX/bin) in PATH")
    converter = Path(converter).resolve()
    return converter, converter.parent.parent / "share/model_specs"


def publisher_python(state):
    return env_python(state, "publisher", "torch==2.9.1", "safetensors==0.5.3", "numpy==1.26.4", torch_backend="cpu")


def publisher_gguf(model, state, python, staging, source, name, precision):
    """The audio.cpp GGUF of `model` written from the publisher checkpoint `source` at `precision` (tools/publisher_gguf.py)."""
    converter, specs = audiocpp_gguf()
    assets = staging / "publisher"
    fetch_snapshot(state, source, assets)
    # f32, bf16 and f16 start from the writer's F32 file (the publisher's values); bf16 and f16 then change the matmul
    # weights only (tools/gguf_retype.py), like every other pack: the writer's own bf16 type also stores biases, norms
    # and convolutions as BF16, which the GGML graph route cannot run.
    float_type = precision in FLOAT_PRECISIONS
    output = staging / (name if precision == "f32" or not float_type else f"f32-{name}")
    run(python, ROOT / "tools/publisher_gguf.py", model, "--assets", assets, "--type", "orig" if float_type else precision,
        "--output", output, "--converter", converter, "--model-spec", specs / PUBLISHER_SPEC[model],
        "--work-dir", staging / "stage")
    shutil.rmtree(assets)
    shutil.rmtree(staging / "stage")
    if precision in ("bf16", "f16"):
        output = retype_gguf(state, output, name, precision)
    return output


def turbo_clone(backend, destination):
    state = destination.parents[1] / ".setup"
    with tempfile.TemporaryDirectory(prefix=".turbo-clone-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        files = {f"turbo/onnx-clone/{name}": pack / name for name in TURBO_CLONE_FILES}
        files.update({f"turbo/onnx-clone/{name}": pack / "onnx-clone" / name for name in TURBO_CLONE_SIDECARS})
        if not fetch_ready_pack(files):
            fetch_snapshot(state, "turbo-clone", pack)
        for filename in TURBO_CLONE_FILES:
            if not (pack / filename).is_file():
                raise ValueError(f"Chatterbox Turbo clone pack is missing {filename}")
        for filename in TURBO_CLONE_SIDECARS:
            (pack / "onnx-clone" / filename).rename(pack / filename)
        (pack / "onnx-clone").rmdir()
        manifest = {"backend": "onnx", "variant": "turbo", "model_id": TURBO_CLONE_REPO,
                    "sample_rate": 24000, "default_voice": "", "cangjie": "",
                    "perth_encoder": "perth_encoder.bin", **TURBO_CLONE_GRAPHS}
        (pack / "chatterboxcpp.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        write_config(pack, destination, backend, name="chatterbox-turbo", revision=TURBO_CLONE_REVISION, dtype="fp32",
                     default_voice="default", options={"onnx_clone": True, "sentence_streaming": True})
        pack.rename(destination)


def turbo(backend, destination, precision=None, *, convert=False):
    """Default route: one Q8_0 GGUF on every backend. Android, Arm Linux CPUs and Apple Metal run it on the GGML graph
    (plugin chatterbox-turbo-ggml); CUDA, ROCm, x86-64 Linux CPUs and Apple CPU run hand-tuned kernels that read the
    same GGUF tensors (plugin chatterbox-turbo).

    The publisher's Perth watermark encoder (resemble-perth, same pin as the publisher) is appended to the GGUF so the
    plugin watermarks like ChatterboxTurboTTS.generate; every upstream tensor and key is copied unchanged."""
    precision = precision or "q8_0"
    with tempfile.TemporaryDirectory(prefix=".turbo-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack = staging / "assets", staging / "pack"
        pack.mkdir()
        filename = f"chatterbox-turbo-{precision}-perth.gguf"
        ready = {f"turbo/variants/{filename}": pack / filename}
        if not convert and ready_pack_available(ready):
            fetch_ready_pack(ready)
        elif precision == "q8_0" and not convert:
            fetch_gguf("KittenML/Chatterbox-Turbo-GGUF", TURBO_READY_REVISION, filename,
                       pack / filename, TURBO_READY_SHA256)
        else:
            state = destination.parents[1] / ".setup"
            deps = ROOT / "models/turbo/tools/requirements-pack.txt"
            python = env_python(state, "turbo", "--no-deps", "-r", deps, "gguf==0.19.0", torch_backend="cpu")
            if precision == "q8_0":
                assets.mkdir()
                source = assets / Path(TURBO_GGUF).name
                fetch_gguf("audio-cpp/audio.cpp-gguf", TURBO_GGUF_REVISION, TURBO_GGUF, source, TURBO_GGUF_SHA256)
            else:
                source = publisher_gguf("turbo", state, publisher_python(state), staging, "turbo-native",
                                        f"chatterbox-turbo-{precision}.gguf", precision)
            run(python, ROOT / "models/ggml_tts/tools/turbo_gguf_perth.py", source, pack / filename)
        if backend == "cuda":  # hand-tuned CUDA kernels reading the same GGUF (T3 stays Q8_0 on the device)
            plugin, options = None, {"kv_gib": 0.25, "max_slots": 8, "t3_cublas": 0, "watermark": True}
        elif backend == "rocm":  # hand-tuned HIP kernels reading the same GGUF
            plugin, options = None, {"pack": str(destination / filename), "kv_mb": 192, "max_slots": 8,
                                     "render_workers": 1}
        elif backend == "cpu" and sys.platform == "linux" and platform.machine() == "x86_64":
            plugin, options = None, None  # hand-tuned AVX2 kernels reading the same GGUF (T3 stays Q8_0)
        elif backend == "cpu" and sys.platform == "darwin" and platform.machine() == "arm64":
            # Apple CPU: hand-tuned route (T3 batched across requests, render products on Accelerate), T3 kept Q8_0
            plugin, options = None, {"t3_gguf": str(destination / filename), "slots": 8}
        else:
            plugin, options = "chatterbox-turbo-ggml", {"threads": 4, "sample_rate": 24000}
        apple_cpu = plugin is None and backend == "cpu" and sys.platform == "darwin"
        dtype, quant = dtype_quant(precision)
        write_config(pack, destination, backend, name="chatterbox-turbo", revision=TURBO_GGUF_REVISION,
                     dtype=dtype, quant=quant, default_voice="default", filename=filename,
                     plugin=plugin, options=options,
                     limits={"max_inflight": 8, "native_formats": ["wav", "pcm"]} if apple_cpu
                     else {"max_inflight": 1} if backend == "rocm"  # this runner hangs with several requests at once
                     else {"max_inflight": 8} if backend == "cuda" and precision in ("f32", "f16", "q8_0")
                     else None if plugin is None else {"native_formats": ["wav", "pcm"]})
        pack.rename(destination)


def turbo_native(backend, destination):
    """Hand-tuned FP32 route (plugin chatterbox-turbo): per-backend packs exported from the publisher checkpoint."""
    state = destination.parents[1] / ".setup"
    deps = ROOT / "models/turbo/tools/requirements-pack.txt"
    python = env_python(state, "turbo", "--no-deps", "-r", deps, torch_backend="cpu")
    with tempfile.TemporaryDirectory(prefix=".turbo-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack = staging / "assets", staging / "pack"
        fetch_snapshot(state, "turbo-native", assets)
        pack.mkdir()
        if backend == "cuda":
            run(python, ROOT / "models/turbo/tools/export_pack.py", "--assets", assets, "--out", pack)
        elif backend == "rocm":
            run(python, ROOT / "models/turbo/hip/tools/make_pack.py", "--assets", assets,
                "--device", "cpu", "--out", pack / "turbo.vcpack")
        else:
            run(python, ROOT / "models/turbo/cpu/tools/make_pack.py", "--assets", assets, "--out", pack / "turbo-cpu.vcpack")
        options = {"pack": str(destination / "turbo.vcpack")} if backend == "rocm" else None
        write_config(pack, destination, backend, name="chatterbox-turbo", revision=TURBO_REVISION,
                     dtype="fp32", default_voice="default", options=options)
        pack.rename(destination)


def kyutai(backend, destination):
    state = destination.parents[1] / ".setup"
    torch_backend = {"cpu": "cpu", "cuda": "cu128", "rocm": "rocm6.4"}[backend]
    python = env_python(
        state, f"kyutai-{backend}", "torch==2.9.1", "torchaudio==2.9.1", "numpy==2.2.6", "safetensors==0.7.0",
        "huggingface-hub==0.36.2", "pydantic==2.12.5", "julius==0.2.7", "aiohttp==3.11.18",
        "msgpack==1.1.2", "moshi @ git+https://github.com/kyutai-labs/moshi.git@"
        "e6a55d2722a65870ef52a6c9f6ecfc0e90f38362#subdirectory=moshi", torch_backend=torch_backend)
    with tempfile.TemporaryDirectory(prefix=".kyutai-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack = staging / "assets", staging / "pack"
        fetch_snapshot(state, "kyutai", assets)
        if backend == "cpu":
            run(python, "-m", "models.kyutai.cpu.tools.export_pack", "--assets", assets, "--out", pack)
            (assets / "model").rename(pack / "model")
        elif backend == "cuda":
            run(python, "-m", "models.kyutai.tools.make_pack", "--assets", assets, "--out", pack)
        else:
            run(python, ROOT / "models/kyutai/hip/tools/export_pack.py", "--assets", assets, "--out", pack,
                "--device", rocm_export_device(python))
        precision = {"cpu": "bf16-storage+fp32", "cuda": "bf16+fp32-mimi", "rocm": "bf16+fp32"}
        write_config(pack, destination, backend, name="kyutai", revision=KYUTAI_REVISION, dtype=precision[backend])
        pack.rename(destination)


def vieneu(backend, destination):
    state = destination.parents[1] / ".setup"
    torch_backend = {"cpu": "cpu", "android": "cpu", "cuda": "cu128", "rocm": "rocm6.4"}[backend]
    python = env_python(
        state, f"vieneu-{torch_backend}", "torch==2.8.0", "torchaudio==2.8.0", "transformers==5.7.0", "numpy==2.2.6",
        "safetensors==0.7.0", "huggingface-hub==1.13.0", "onnx==1.17.0", "onnxruntime==1.24.4",
        "sea-g2p==0.9.1", "resemble-perth==1.0.1", "setuptools==80.9.0", "librosa==0.11.0", "soxr==1.1.0",
        "soundfile==0.13.1", torch_backend=torch_backend)
    hub_python = env_python(state, "hf", "huggingface-hub==0.36.0")
    with tempfile.TemporaryDirectory(prefix=".vieneu-", dir=destination.parent) as staging:
        staging = Path(staging)
        assets, pack, source = staging / "assets", staging / "pack", staging / "vieneu-source"
        fetch_mode = "--download-vieneu-pytorch" if backend in {"cuda", "rocm"} else "--download-vieneu-onnx"
        run(hub_python, Path(__file__).resolve(), fetch_mode, assets)
        fetch_source("https://github.com/pnnbao97/VieNeu-TTS.git", VIENEU_CODE_REVISION, source)
        cpu = ROOT / "models/vieneu/cpu"
        desktop_neon = backend == "cpu" and sys.platform == "darwin" and platform.machine() == "arm64"
        if backend == "android" or desktop_neon:
            arm_tools = ROOT / "models/vieneu/arm/tools"
            codec = assets / "codec"
            run(python, arm_tools / "codec_dyn.py", codec / "moss_audio_tokenizer_decode_step.onnx",
                codec / "moss_audio_tokenizer_decode_step_dyn.onnx")
            lmpack = staging / "vieneu.vcpk"
            run(python, cpu / "tools/convert_pack.py", "--onnx-dir", assets / "model/onnx_update", "--out", lmpack)
            if desktop_neon:
                pack.mkdir()
                run(python, cpu / "tools/convert_codec.py", "--onnx", codec / "moss_audio_tokenizer_decode_step.onnx",
                    "--out", pack / "moss-codec.vcpk")
            run(python, arm_tools / "make_pack.py", "--source", source, "--assets", assets,
                "--vcpk", lmpack, "--out", pack)
            if desktop_neon:
                write_config(pack, destination, backend, name="vieneu-v3-turbo", revision=VIENEU_REVISION,
                             dtype="bf16-storage+fp32", quant="dynamic-int8-acoustic", default_voice="hai_dang",
                             options={"codec": "native"})
        elif backend == "cpu":
            sea = staging / "sea"
            bash = os.getenv("MM_VIENEU_BASH", "bash")
            utf8_env = {**os.environ, "PYTHONUTF8": "1"}
            run(bash, cpu / "frontend/prepare_sea_g2p.sh", sea, env={**utf8_env, "PYTHON": sys.executable})
            run(bash, cpu / "tools/build_pack.sh", pack, assets, source, python, python, sea, env=utf8_env)
            write_config(pack, destination, backend, name="vieneu-v3-turbo", revision=VIENEU_REVISION,
                         dtype="fp32", quant="dynamic-int8-acoustic")
        else:
            prepare_vieneu_gpu(python, backend, destination, staging, assets, source, pack)
        pack.rename(destination)


def prepare_vieneu_gpu(python, backend, destination, staging, assets, source, pack):
    vieneu_root = ROOT / "models/vieneu"
    pack.mkdir()
    (assets / "codec-native").rename(assets / "codec")
    sea = staging / "sea"
    run("bash", vieneu_root / "cpu/frontend/prepare_sea_g2p.sh", sea)
    shutil.copy2(sea / "sea_g2p.bin", pack)
    if backend == "cuda":
        stem = "vieneu-cuda"
        run(python, vieneu_root / "cuda/tools/convert_pack.py", "--code", source, "--assets", assets,
            "--out", pack / stem)
        filename = stem + ".bin"
        sea_source = staging / "sea-g2p"
        fetch_source("https://github.com/pnnbao97/sea-g2p.git", SEA_G2P_CODE_REVISION, sea_source)
        run("cargo", "build", "--manifest-path", sea_source / "Cargo.toml", "--target-dir", sea_source / "target", "--release",
            "--no-default-features", "--features", "capi")
        library = "libsea_g2p_rs.so"
        shutil.copy2(sea_source / "target/release" / library, pack)
        run(python, vieneu_root / "cuda/tools/convert_perth.py", "--out", pack / "perth.bin")
        wheel_libs = Path(subprocess.check_output(
            [python, "-c", "from pathlib import Path; import soxr; print(Path(soxr.__file__).resolve().parents[1] / 'soxr.libs')"],
            text=True).strip())
        soxr_libraries = sorted(wheel_libs.glob("libsoxr*.so.*"))
        if soxr_libraries:
            shutil.copy2(soxr_libraries[0], pack / "libsoxr.so.0")
        else:
            try:
                CDLL("libsoxr.so.0")
            except OSError as error:
                raise ValueError(f"VieNeu CUDA requires system libsoxr.so.0: {error}") from error
        options = {"g2p_library": str(destination / library), "g2p_dict": str(destination / "sea_g2p.bin"),
                   "perth_dir": str(destination)}
    else:
        filename = "vieneu-hip.safetensors"
        run(python, vieneu_root / "hip/tools/make_pack.py", "--source", source, "--assets", assets,
            "--out", pack / filename, "--device", rocm_export_device(python))
        shutil.copy2(assets / "model/update/tokenizer.json", pack / "tokenizer.json")
        run(python, vieneu_root / "cpu/tools/convert_perth.py", "--out", pack / "perth.vcpk")
        options = {"frontend": "native"}
    write_config(pack, destination, backend, name="vieneu-v3-turbo", revision=VIENEU_REVISION, dtype="bf16+fp32",
                 filename=filename, options=options)


def media_pack(model, files, destination, config_filename, *, converter=None, settings=None, gguf=None, types=None,
               ready=None, release_files=None, gguf_copy=(), finalize=None, packed_config=False):
    with tempfile.TemporaryDirectory(prefix=f".{model}-", dir=destination.parent) as staging:
        model_root = Path(staging)
        upstream, pack = model_root / "upstream", model_root / "pack"
        if ready is None and release_files is None:
            fetch_snapshot(destination.parents[1] / ".setup", model, upstream)
        config = json.loads((ROOT / "config/media" / config_filename).read_text(encoding="utf-8"))
        entry = config["models"][0]
        for field, overrides in (settings or {}).items():
            if isinstance(overrides, dict):
                entry.setdefault(field, {}).update(overrides)
            else:
                entry[field] = overrides
        assets = entry["assets"]
        (pack / "assets").mkdir(parents=True)
        if release_files is not None:
            downloads = {name: pack / assets[part] for part, name in release_files.items()}
            if not fetch_ready_pack(downloads):
                raise ValueError(f"the pinned release {model} pack is incomplete")
        for part, source in (() if release_files is not None else files.items()):
            source = upstream / source
            filename = Path(assets[part])
            target = pack / filename
            if ready is not None:
                repository, revision, objects = ready
                remote, checksum = objects[part]
                fetch_gguf(repository, revision, f"bf16/{remote}", target, checksum)
            elif part in gguf_copy:
                run(sys.executable, ROOT / "tools/safetensors_to_gguf.py", target, source)
            elif part in (gguf or {}):
                flag, weight_type = gguf[part]
                if source.suffix == ".pth":  # the publisher's original VAE state dict, which ed-convert reads as safetensors
                    state = destination.parents[1] / ".setup"
                    python = env_python(state, "pth", "torch==2.9.1", "safetensors==0.5.3", "numpy==1.26.4", torch_backend="cpu")
                    run(python, ROOT / "tools/pth_to_safetensors.py", source, source.with_suffix(".safetensors"))
                    source = source.with_suffix(".safetensors")
                run(edge_converter(), flag, source, "--type", weight_type, "-o", target)
            elif converter and part in (types or {}):  # sd-cli conversion at the part's weight type
                weight_type = types[part]
                if part == "text_encoder":
                    run(sys.executable, ROOT / "tools/extract_ltx_gemma4_tokenizer.py",
                        source, pack / "assets/ltx25-tokenizer.json")
                run(converter, "-M", "convert", "-m", source, "--type", weight_type, "-o", target)
                if part == "text_encoder" and weight_type == "q8_0" and sha256(target) != LTX_TEXT_Q8_SHA256:
                    raise ValueError("LTX Gemma 4 GGUF differs from the verified Q8_0 conversion")
                if weight_type == "bf16" and filename.name in LTX_VAE_GGUF_SHA256 and \
                        sha256(target) != LTX_VAE_GGUF_SHA256[filename.name]:
                    raise ValueError(f"{filename.name} differs from the verified BF16 GGUF repack")
            else:
                source.rename(target)
        for part in files:
            assets[part] = str(destination / assets[part])
        if ready is None and release_files is None:
            (upstream / "sources.json").rename(pack / "sources.json")
        if finalize is not None:
            finalize(pack, entry)
        (pack / "server.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if packed_config:
            entry["options"]["weight_storage"] = "packed"
            (pack / "server-packed.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        pack.rename(destination)


# The Comfy-Org fp16 DiT and VAE files are F16, so the F16 GGUF repack keeps every weight (clips byte-identical to the
# safetensors path on CUDA and Linux CPU). The Wan-AI Diffusers files are F32; this pack is not compared with them.
WAN_GGUF = {"diffusion": ("--diffusion-model", "f16"), "vae": ("--vae", "f16")}


def edge_converter():
    converter = shutil.which("ed-convert")
    if not converter:
        raise ValueError("put ed-convert from the Wan SDK (tools/build_edge_wan_sdk.sh PREFIX, PREFIX/bin) in PATH")
    return Path(converter).resolve()


def wan_precision(backend, destination, precision, *, ready=False):
    """Wan2.2 at one weight type. F32 and BF16 are written from the publisher checkpoints (Wan-AI F32 DiT and original
    VAE, Diffusers BF16 umT5) by ed-convert, so they hold the weights the reference pipeline loads. F16 converts the
    Comfy-Org F16 DiT and VAE (the F16 cast of the same F32 values) with city96's F16 umT5; Q8_0 and Q4_K_S are
    QuantStack's GGUFs with city96's text encoder of that type and the F16 VAE."""
    publisher = precision in ("f32", "bf16")
    float_type = precision in FLOAT_PRECISIONS
    vae_type = precision if float_type else "f16"
    text_label = "BF16" if precision == "bf16" else WAN_TEXT[precision]
    if publisher:
        files = {"diffusion": "weights/diffusion_pytorch_model.safetensors.index.json", "vae": "weights/Wan2.2_VAE.pth",
                 "text_encoder": "text/text_encoder/model.safetensors.index.json"}
    else:
        files = {"diffusion": WAN_FILES["diffusion"] if float_type else f"denoiser/{WAN_QUANTSTACK[precision]}",
                 "vae": WAN_FILES["vae"], "text_encoder": f"text/umt5-xxl-encoder-{WAN_TEXT[precision]}.gguf"}
    dtype, quant = dtype_quant(precision)
    settings = {"assets": {"diffusion": f"assets/wan2.2_ti2v_5B_{precision}.gguf",
                           "vae": f"assets/wan2.2_vae_{vae_type}.gguf",
                           "text_encoder": f"assets/umt5-xxl-encoder-{text_label}.gguf"},
                "identity": {"dtype": dtype, "quant": quant}}
    if backend == "metal":
        settings["options"] = {"threads": 6, "max_vram_gb": 0}
    elif backend == "cpu":
        settings["options"] = {"threads": 16, "max_vram_gb": 0, "dit_offload": False, "text_encoder_offload": False,
                               "vae_offload": False, "stage_weights": True}
    elif backend == "rocm":
        # Left to the 21 GB budgeted placement, umT5 does not fit beside the resident DiT, so it streams in two ~9.5 GB
        # segments and the VAE is re-uploaded per decode tile (RX 7900 XTX BF16: 19,698 MiB device peak). Offloading
        # umT5 keeps the DiT and VAE resident and streams umT5 in <= 1.3 GB segments plus its 4 GB embedding table:
        # 15,499 MiB peak, byte-identical clips, 13% faster.
        settings["options"] = {"text_encoder_offload": True}
    gguf = {"vae": ("--vae", SD_TYPES[vae_type])}
    if float_type:
        gguf["diffusion"] = ("--diffusion-model", SD_TYPES[precision])
    if publisher:
        gguf["text_encoder"] = ("--t5xxl", SD_TYPES[precision])
    objects = ("KittenML/Wan2.2-TI2V-5B-GGUF", WAN_READY_BF16_REVISION, WAN_READY_BF16) if ready and precision == "bf16" else None
    release_files = None
    if ready and precision in ("f32", "f16", "q8_0"):
        dit_dir = "desktop" if precision == "f16" else precision
        vae_dir = "f32" if precision == "f32" else "desktop"
        text_dir = "desktop" if precision == "q8_0" else precision
        published = {
            "diffusion": f"wan/{dit_dir}/wan2.2_ti2v_5B_{precision}.gguf",
            "vae": f"wan/{vae_dir}/wan2.2_vae_{vae_type}.gguf",
            "text_encoder": f"wan/{text_dir}/umt5-xxl-encoder-{text_label}.gguf",
        }
        if ready_pack_available(published.values()):
            release_files = published
    media_pack(f"wan-{precision}", files, destination, "wan-edge.json", settings=settings, gguf=gguf, ready=objects,
               release_files=release_files)


def download_wan_q4(backend, destination):
    with tempfile.TemporaryDirectory(prefix=".wan-q4-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        pack.mkdir()
        if backend == "android":
            for local, (repository, revision, filename, checksum) in WAN_Q4_READY.items():
                fetch_gguf(repository, revision, filename, pack / local, checksum)
        else:
            config = json.loads((ROOT / "config/media/wan-edge.json").read_text(encoding="utf-8"))
            model = config["models"][0]
            model["identity"]["quant"] = "q4_k_s"
            model["options"].update(threads=6, max_vram_gb=0)
            (pack / "assets").mkdir()
            for part, local in (("diffusion", "dit.gguf"), ("text_encoder", "t5.gguf"), ("vae", "vae.gguf")):
                repository, revision, filename, checksum = WAN_Q4_READY[local]
                path = Path("assets") / ("wan2.2_vae_f16.gguf" if part == "vae" else filename)
                fetch_gguf(repository, revision, filename, pack / path, checksum)
                model["assets"][part] = str(destination / path)
            (pack / "server.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        pack.rename(destination)


def wan(backend, destination, precision=None, *, convert=False):
    if precision:
        return wan_precision(backend, destination, precision, ready=not convert)
    if backend == "metal":
        settings = {
            "assets": {name: f"assets/{Path(filename).name}" for name, filename in WAN_METAL_FILES.items()}
            | {"vae": "assets/wan2.2_vae_f16.gguf"},
            "identity": {"quant": "q4_k_s"},
            "options": {"threads": 6, "max_vram_gb": 0},
        }
        media_pack("wan-metal", WAN_METAL_FILES, destination, "wan-edge.json", settings=settings,
                   gguf={"vae": WAN_GGUF["vae"]})
    else:
        settings = None
        if backend == "cpu":
            # stage_weights: umT5, DiT and VAE each loaded for their phase only (peak 18.1 -> 10.1 GB, ~4% slower).
            settings = {"options": {"threads": 16, "max_vram_gb": 0, "dit_offload": False,
                                    "text_encoder_offload": False, "vae_offload": False, "stage_weights": True}}
        release_files = {
            "diffusion": "wan/desktop/wan2.2_ti2v_5B_f16.gguf",
            "vae": "wan/desktop/wan2.2_vae_f16.gguf",
            "text_encoder": "wan/desktop/umt5-xxl-encoder-Q8_0.gguf",
        }
        if convert or not ready_pack_available(release_files.values()):
            release_files = None
        media_pack("wan", WAN_FILES, destination, "wan-edge.json", settings=settings, gguf=WAN_GGUF,
                   release_files=release_files)


def ltx(backend, destination, precision=None, *, convert=False):
    settings = {}
    if backend == "cpu":
        settings = {"options": {"threads": 16, "max_vram_gb": 0, "dit_offload": False,
                                "text_encoder_offload": False, "vae_offload": False, "mapped_weights": True}}
    elif backend == "rocm":
        settings = {"options": {"max_vram_gb": 22.0}}
    elif backend == "cuda" and precision == "bf16":
        # The engine budgets min(free VRAM, cap), so a cap above any card means "use what is free"; 0 keeps only 0.85x.
        settings = {"options": {"max_vram_gb": 1000}}
    if backend in ("cpu", "metal"):  # a short clip, as in the catalog
        settings["defaults"] = {"num_frames": 9, "steps": 6}
    files, model = LTX_FILES, "ltx"
    types = {"text_encoder": "q8_0", "vae": "bf16", "audio_vae": "bf16"}
    if precision:
        # F32, BF16 and F16 convert the publisher's BF16 transformer; Q8_0 and Q4_K_S are vantagewithai's GGUFs. The
        # text encoder converts to the type; the VAEs follow F32 and F16 and stay BF16 for the others.
        model, float_type = f"ltx-{precision}", precision in FLOAT_PRECISIONS
        label = {"f32": "F32", "bf16": "bf16", "f16": "F16", "q8_0": "Q8_0", "q4_k": "Q4_K"}[precision]
        vae_type = precision if precision in ("f32", "f16") else "bf16"
        files = {**LTX_FILES, "diffusion": f"publisher/{LTX_TRANSFORMER}" if float_type else
                 f"denoiser/{LTX_DENOISER[precision]}"}
        types = {"text_encoder": SD_TYPES[precision], "vae": vae_type, "audio_vae": vae_type,
                 **({"diffusion": SD_TYPES[precision]} if float_type else {})}
        dtype, quant = dtype_quant(precision)
        settings["assets"] = {"diffusion": f"assets/ltx-2.5-22b-dev-transformer-{label}.gguf",
                              "text_encoder": f"assets/gemma4-12b-with-proj-ltx-2.5-{label}.gguf",
                              "vae": f"assets/ltx-2.5-video-vae-conv-{vae_type}.gguf",
                              "audio_vae": f"assets/ltx-2.5-audio-vae-{vae_type}.gguf"}
        settings["identity"] = {"dtype": dtype, "quant": quant}
    if not convert:
        assets = settings.get("assets")
        if assets is None:
            default = json.loads((ROOT / "config/media/ltx-edge.json").read_text(encoding="utf-8"))
            assets = default["models"][0]["assets"]
        variant = precision or "q8_0"
        vae_variant = precision if precision in ("f32", "f16") else "bf16"
        release_files = {
            part: f"ltx/{vae_variant if part in {'vae', 'audio_vae'} else variant}/{Path(name).name}"
            for part, name in assets.items()
        }
        tokenizer = "ltx/bf16/ltx25-tokenizer.json"
        if ready_pack_available((*release_files.values(), tokenizer)):
            def add_tokenizer(pack, _entry):
                if not fetch_ready_pack({tokenizer: pack / "assets/ltx25-tokenizer.json"}):
                    raise ValueError("the pinned release LTX tokenizer is missing")

            return media_pack(model, release_files, destination, "ltx-edge.json", settings=settings,
                              release_files=release_files, finalize=add_tokenizer)
    converter = shutil.which("sd-cli")
    if not converter:
        raise ValueError("put the pinned sd-cli in PATH to prepare LTX. See server/README.md")
    if sys.platform == "linux" and backend == "cpu" and precision == "bf16" and not convert:
        model = "ltx-bf16-upstream"
        files["diffusion"] = f"denoiser/{LTX_BF16_UPSTREAM[2]}"
        del types["diffusion"]
    media_pack(model, files, destination, "ltx-edge.json", converter=Path(converter).resolve(), settings=settings or None,
               types=types)


def flux(backend, destination, precision=None, *, convert=False):
    # Exact settings: BF16 text weights with FP32 activations reproduce the FP32 pack bit for bit; the
    # prompt cache reuses identical encodings of a repeated prompt (sd.cpp and mflux cache by default too).
    # CPU: the Q8_0 DiT stays packed and its matmuls run in FP32 (AVX2 kernel); text layers stream from the GGUF.
    # One thread per physical core (half the logical CPUs), at most 16: 16 was measured; more add little (clock drops).
    threads = min(16, max(1, (os.cpu_count() or 2) // 2))
    options = {"device": "CPU", "threads": threads, "text_threads": threads, "weight_storage": "packed", "float32_compute": True,
               "text_float32": False, "text_float32_compute": True, "stream_text": True} if backend == "cpu" else {
        "stream_text": True, "direct_vae_decode": True, "pin_text_weights": True,
        "text_float32": False, "text_float32_compute": True}
    if backend == "rocm":
        # Q8_0 DiT kept packed; matmul inputs rounded to F16 with FP32 sums on RDNA3 WMMA (GGML with
        # tools/flux_q8f16_ggml.patch). Perceptually equal to the FP32 pack, not bit-exact.
        options.update(device="ROCm0", weight_storage="packed", float16_activations=True)
    if backend in ("cuda", "rocm"):
        options.update(fused_attention=True, direct_vae_encode=True, bfloat16_conditioning=True)
    if backend == "cuda":  # short F16 sums on GeForce GPUs (GGML with tools/ggml_cuda_f16_sums.patch)
        options.update(float16_sums=True)
    if os.name == "nt" and backend == "cuda" and precision in (None, "q8_0"):
        options.update(device="CUDA0", weight_storage="packed", pin_text_weights=False, float32_compute=False)
    options["prompt_cache_mb"] = 64
    settings, model, files, converter, types = {"options": options}, "flux", FLUX_FILES, None, None
    linux_cpu = sys.platform == "linux" and backend == "cpu"
    release_denoisers = {
        "f32": "flux/variants/flux-klein-f32.gguf",
        "bf16": "flux/flux-klein-bf16.gguf",
        "f16": "flux/variants/flux-3-image-klein-F16.gguf",
        **{kind: f"flux/variants/{file}" for kind, file in FLUX_DENOISER.items()},
    }
    release_files = {
        "diffusion": release_denoisers.get(precision or "q8_0"),
        "text": "flux/flux-text-bf16.gguf",
        "vae": "flux/flux2-vae.gguf",
        "upsampler_prompts": "flux/system_prompts.json",
    }
    release_ready = not convert and ready_pack_available(release_files.values())
    original_precision_ready = release_ready and precision in FLOAT_PRECISIONS
    publisher_denoiser = original_precision_ready or sys.platform == "linux" and convert and (
        precision == "bf16" or (backend == "cpu" and precision in FLOAT_PRECISIONS)
    )
    upstream_denoiser = linux_cpu and precision in ("bf16", "f16") and not convert
    retype_diffusion = precision in FLOAT_PRECISIONS
    if publisher_denoiser or upstream_denoiser:
        model = "flux-bf16-publisher" if publisher_denoiser else f"flux-{precision}-upstream"
        denoiser = "model.safetensors"
        if upstream_denoiser:
            denoiser = (FLUX_BF16_UPSTREAM if precision == "bf16" else FLUX_F16_UPSTREAM)[2]
        files = {**FLUX_FILES, "diffusion": f"denoiser/{denoiser}"}
        settings["assets"] = {"diffusion": f"assets/flux-klein-{precision}.gguf"}
        options["text_float32_compute"] = False
        if publisher_denoiser and backend != "cpu":
            options.update(weight_storage="packed", float16_activations=backend == "rocm" and precision == "f16")
        if backend in ("cuda", "rocm") and precision == "bf16":
            options["bfloat16_matmuls"] = True
        retype_diffusion = publisher_denoiser and precision != "bf16"
    elif precision and precision != "q8_0":
        # The DiT only: Q4_K is leejet's GGUF; F32, BF16 and F16 are leejet's Q8_0 values written at that type (the
        # publisher's BF16 checkpoint is gated). The text encoder and VAE keep their publisher precision.
        model, float_type = f"flux-{precision}", precision in FLOAT_PRECISIONS
        files = {**FLUX_FILES, "diffusion": f"denoiser/{FLUX_DENOISER['q8_0' if float_type else precision]}"}
        settings["assets"] = {"diffusion": f"assets/flux-klein-{precision}.gguf"}
    if precision:
        dtype, quant = dtype_quant(precision)
        settings["identity"] = {"dtype": dtype, "quant": quant}
    if publisher_denoiser or upstream_denoiser:
        settings["identity"]["model_revision"] = FLUX_PUBLISHER[1]
    if release_ready:
        settings.setdefault("assets", {}).update(text="assets/flux-text-bf16.gguf", vae="assets/flux2-vae.gguf")
        if backend == "cpu":
            settings["queue_timeout_ms"] = 600000
        elif backend == "rocm":
            # RX 7900 XTX: ~4.8 s per image, so the 10 s default rejected the fourth queued request (HTTP 429) at C4.
            settings["queue_timeout_ms"] = 60000
        packed_config = sys.platform == "linux" and backend == "cuda" and precision in (None, "q8_0", "q4_k")
        return media_pack(model, release_files, destination, "flux-image-3.json",
                          settings=settings, release_files=release_files, packed_config=packed_config)

    def finalize(pack, entry):
        assets = entry["assets"]
        dit, text, vae = (pack / Path(assets[part]).relative_to(destination)
                          for part in ("diffusion", "text", "vae"))
        if retype_diffusion:
            retype_gguf(destination.parents[1] / ".setup", dit, dit.name, precision)
        if backend == "cpu":
            entry["queue_timeout_ms"] = 600000
        elif backend == "rocm":
            entry["queue_timeout_ms"] = 60000
        tool = ROOT / "tools/safetensors_to_gguf.py"
        text_gguf, vae_gguf = pack / "assets/flux-text-bf16.gguf", pack / "assets/flux2-vae.gguf"
        run(sys.executable, tool, text_gguf, text / "model.safetensors.index.json",
            "--prefix", "model.language_model.", "--tokenizer", text / "tokenizer.json")
        run(sys.executable, tool, vae_gguf, vae)
        for weight in (dit, text_gguf, vae_gguf):
            with weight.open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    raise ValueError(f"{weight.name} is not a GGUF file")
        shutil.rmtree(text)
        vae.unlink()
        assets.update(text=str(destination / text_gguf.relative_to(pack)),
                      vae=str(destination / vae_gguf.relative_to(pack)))

    media_pack(model, files, destination, "flux-image-3.json", settings=settings, converter=converter, types=types,
               gguf_copy=("diffusion",) if publisher_denoiser else (), finalize=finalize)


def qwen_image(backend, destination, precision=None, *, ready=False):
    with tempfile.TemporaryDirectory(prefix=".qwen-image-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        assets = pack / "assets"
        if ready and precision not in (None, "bf16"):
            files = {f"qwen-image-2.1/{precision if name == 'transformer.gguf' else 'bf16'}/{name}": assets / name
                     for name in QWEN_IMAGE_READY_BF16}
            if not fetch_ready_pack(files):
                raise ValueError("the pinned Qwen Image pack is incomplete")
        elif ready:
            for filename, checksum in QWEN_IMAGE_READY_BF16.items():
                target = assets / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                fetch_gguf("KittenML/Image-2.1-GGUF", QWEN_IMAGE_READY_BF16_REVISION,
                           f"bf16/{filename}", target, checksum)
        else:
            fetch_snapshot(destination.parents[1] / ".setup", "qwen-image-2.1", assets)
            for filename in QWEN_IMAGE_FILES:
                if not (assets / filename).is_file():
                    raise ValueError(f"Qwen Image pack is missing {filename}")
            convert_qwen_image(assets, QWEN_IMAGE_REVISION)
            if precision and precision != "bf16":  # the DiT only; the text encoder and VAE keep the publisher's BF16
                retype_gguf(destination.parents[1] / ".setup", assets / "transformer.gguf", "transformer.gguf", precision)
            for source in QWEN_IMAGE_SOURCES.values():
                index = assets / source
                shards = set(json.loads(index.read_text())["weight_map"].values()) if index.suffix == ".json" else ()
                for shard in shards:
                    (index.parent / shard).unlink()
                index.unlink()
            (assets / "sources.json").rename(pack / "sources.json")
        config = json.loads((ROOT / "config/media/qwen-image-21.json").read_text(encoding="utf-8"))
        model = config["models"][0]
        model["assets"]["root"] = str(destination / "assets")
        dtype, quant = dtype_quant(precision or "bf16")
        model["identity"].update(dtype=dtype, quant=quant)
        model["options"]["device"] = QWEN_IMAGE_DEVICES[backend]
        if backend == "cpu":
            # Verified CPU defaults: pixel-identical within one channel value to the publisher, faster edits, lower RSS.
            model["options"].update(stream_text_weights=True, discard_text_pages=True, cache_edit_prefix=True,
                                    transpose_attention_values=True, direct_vae_convolution=True)
        else:
            model["options"].update(stream_edit_text=True, accelerator_vision=True)
        if backend == "cuda":  # same as the CLI catalog
            model["options"].update(stream_edit_text=False, accelerator_text=True, discard_text_pages=True,
                                    direct_vae_convolution=True, flash_attention=True, float16_sums=True)
            if precision in (None, "bf16"):
                model["options"]["bf16_denoise_gemm"] = True
        if backend == "metal":
            # Same as the CLI catalog: the 17.5 GB BF16 text encoder loaded whole swapped a 16 GB Mac to death.
            model["options"].update(stream_text_weights=True, discard_text_pages=True, accelerator_vision=False)
        if backend == "rocm":
            # Same as the CLI catalog.
            model["options"].update(stream_edit_text=False, accelerator_text=True, discard_text_pages=True, offload="auto",
                                    direct_vae_convolution=True, flash_attention=True)
            if precision in (None, "bf16"):
                model["options"]["bf16_denoise_gemm"] = True
        (pack / "server.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if backend != "cpu":
            # Low-memory setting: denoising blocks and VAE staged from page-locked host memory, vision encoder on CPU.
            # RTX 4090: about 1.9 GB (generation) and 2.8 GB (edit) of device memory, pixel-identical within one value.
            model["options"].pop("offload", None)  # it would take precedence
            model["options"].update(stream_denoise_blocks=True, accelerator_vision=False)
            (pack / "server-low-memory.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        pack.rename(destination)


def minimax_h3(backend, destination, precision=None):
    with tempfile.TemporaryDirectory(prefix=".minimax-h3-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        upstream = Path(staging) / "upstream"
        assets = pack / "assets/minimax-h3-image"
        fetch_snapshot(destination.parents[1] / ".setup", "minimax-h3", upstream)
        run(sys.executable, ROOT / "tools/minimax-h3-gguf.py", upstream, assets)
        shutil.rmtree(upstream / "text_encoder"), shutil.rmtree(upstream / "vae_diffusers")
        if precision and precision != "bf16":  # the DiT only; the text encoder and VAE keep the publisher's BF16
            transformer = assets / "transformer_diffusers/model.gguf"
            retype_gguf(destination.parents[1] / ".setup", transformer, transformer.name, precision)
        shutil.rmtree(upstream / "transformer_diffusers")
        (upstream / "sources.json").rename(pack / "sources.json")
        config = json.loads((ROOT / "config/media/minimax-h3-image.json").read_text(encoding="utf-8"))
        model = config["models"][0]
        model["assets"]["root"] = str(destination / "assets/minimax-h3-image")
        dtype, quant = dtype_quant(precision or "bf16")
        model["identity"] = {"dtype": dtype, "quant": quant}
        if backend != "cuda":
            model["options"] = {"device": "CPU" if backend == "cpu" else "ROCm0"}
        (pack / "server.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        pack.rename(destination)


CONVERTERS = {
    "qwen-image-2.1": (qwen_image, tuple(QWEN_IMAGE_DEVICES)),
    "wan": (wan, ("cpu", "cuda", "rocm", "metal", "android")),
    "ltx": (ltx, ("cpu", "cuda", "rocm")),
    "flux": (flux, ("cpu", "cuda", "rocm")),
    "minimax-h3": (minimax_h3, ("cpu", "cuda", "rocm")),
    "breeze": (lambda *args: ggml_tts_pack("breeze", *args), ("cpu", "cuda", "rocm", "metal")),
    "qwen3-tts-base": (lambda *args: ggml_tts_pack("qwen3-tts-base", *args), ("cpu", "cuda", "rocm", "metal")),
    "qwen3-tts-custom": (lambda *args: ggml_tts_pack("qwen3-tts-custom", *args), ("cpu", "cuda", "rocm", "metal")),
    "kokoro": (kokoro, ("cpu", "cuda", "rocm", "android")),
    "sano": (sano, ("cpu", "cuda", "rocm", "android")),
    "whisper": (whisper, ("cpu", "cuda", "rocm", "metal", "android", "vulkan")),
    "indic": (indic_pack, ("cpu", "cuda", "rocm", "android")),
    "kyutai": (kyutai, ("cpu", "cuda", "rocm")),
    "mithi": (mithi, ("cpu", "cuda", "rocm", "android")),
    "turbo": (turbo, ("cpu", "cuda", "rocm", "metal", "android")),
    "turbo-clone": (turbo_clone, ("cpu", "cuda")),
    "turbo-native": (turbo_native, ("cpu", "cuda", "rocm", "android")),
    "vieneu": (vieneu, ("cpu", "cuda", "rocm", "android")),
}


def ggml_tts_pack(model, backend, destination, precision=None, *, convert=False):
    """One audio.cpp GGUF for the ggml-tts plugin. Published types are downloaded; the rest are retyped from BF16."""
    repository, revision, directory, stem, shipped = GGML_TTS_PACKS[model]
    precision = precision or GGML_TTS_DEFAULT
    state = destination.parents[1] / ".setup"
    source = precision if precision in shipped else "bf16"
    # written from the publisher checkpoint; the shipped types (bf16, q8_0, Breeze q4_k) are cast or quantised from it
    publisher = convert or (model == "breeze" and precision in ("f32", "f16")) or (
        model in QWEN_TTS_PUBLISHER and precision in ("f32", "f16", "q4_k"))
    with tempfile.TemporaryDirectory(prefix=f".{model}-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        pack.mkdir()
        ready = pack / f"{stem}-{precision}.gguf"
        if not convert and fetch_ready_pack({f"{model}/variants/{ready.name}": ready}):
            file = ready
            source = precision
        elif publisher:
            family, upstream = ("breeze", "breeze-native") if model == "breeze" else ("qwen3tts", f"{model}-publisher")
            file = publisher_gguf(family, state, publisher_python(state), Path(staging), upstream,
                                  f"{stem}-{precision}.gguf", precision)
            file = file.rename(pack / file.name)
        else:
            file = pack / f"{stem}-{source}.gguf"
            fetch_gguf(repository, revision, f"{directory}/{file.name}", file, GGML_TTS_HASHES[model][source])
        if source != precision and not publisher:
            like = None
            if precision == "q4_k" and "q8_0" in shipped:  # keep the tensors the Q8_0 pack keeps at 16-bit or F32
                like = pack / f"{stem}-q8_0.gguf"
                fetch_gguf(repository, revision, f"{directory}/{like.name}", like, GGML_TTS_HASHES[model]["q8_0"])
            file = retype_gguf(state, file, f"{stem}-{precision}.gguf", precision, like=like)
            if like:
                like.unlink()
        options = None
        if backend == "cpu" and sys.platform == "linux":
            options = {"threads": min(8, len(os.sched_getaffinity(0)))}
        dtype, quant = dtype_quant(precision)
        write_config(pack, destination, backend, name=model, revision=revision, dtype=dtype, quant=quant,
                     plugin=model, filename=file.name, options=options,
                     default_voice="ryan" if model == "qwen3-tts-custom" else None)
        pack.rename(destination)


def download_extra_tts(model, backend, destination):
    repository, revision, remote_file, checksum, precision = READY_TTS_EXTRAS[model]
    filename = Path(remote_file).name
    options = None
    if model == "drama" and backend == "cuda" and os.name == "nt":
        options = {"drama_disk_expert_cache_size": 32}
    with tempfile.TemporaryDirectory(prefix=f".{model}-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        pack.mkdir()
        fetch_gguf(repository, revision, remote_file, pack / filename, checksum)
        write_config(pack, destination, backend, name=model, revision=revision, dtype=precision, quant=precision,
                     default_voice="default", filename=filename,
                     options=options)
        pack.rename(destination)


def qwen_tts_native(model, backend, destination, bf16_talker=False, precision_flag=None, *, convert=False):
    variant = QWEN_TTS_NATIVE_VARIANTS[model]
    precision = "Q8_0" if backend == "android" else "F32"
    x86_linux = backend == "cpu" and sys.platform == "linux" and platform.machine() == "x86_64"
    # Publisher BF16 talker: faster with matched quality on CUDA and Metal CustomVoice. ROCm and Metal Base keep F32
    # arithmetic on the BF16 file (qwen_tts_rocm_bf16_f32_acc.patch, Metal half tiles): the F32 GGUF is its exact upcast.
    # x86 Linux CPU CustomVoice: BF16 talker, code predictor requantized to Q8_0 at load (SDK option cp_quant).
    x86_custom = x86_linux and variant == "customvoice"
    bf16 = backend in ("cuda", "rocm", "metal") or x86_custom
    # --bf16-talker on Apple CPU: the BF16 file through the NEON BF16 x F32 GEMV is the F32 talker's arithmetic at half the bytes.
    bf16 = bf16 or bf16_talker
    # x86 CPU Base: talker + code predictor decode streams every weight per frame, so Q8_0 (~3.8x fewer bytes
    # than F32) runs ~2.7x faster at the publisher's Whisper edits and speaker similarity (Ryzen 5 3600, Dec 2026).
    # Apple CPU Base (M4) and CustomVoice (M6), Dec 2026: same bandwidth-bound loop, Q8_0 GEMVs through the NEON dot-product kernels.
    apple = sys.platform == "darwin" and platform.machine() == "arm64"
    q8 = backend == "cpu" and not bf16 and ((variant == "base" and (apple or x86_linux)) or (variant == "customvoice" and apple))
    talker_precision = "BF16" if bf16 else "Q8_0" if q8 else precision
    if precision_flag:  # --precision: the talker and code predictor change, the codec keeps the default precision
        talker_precision = {"f32": "F32", "bf16": "BF16", "f16": "F32", "q8_0": "Q8_0", "q4_k": "Q4_K_M"}[precision_flag]
        q8 = x86_custom = False
    talker = f"qwen-talker-0.6b-{variant}-{talker_precision}.gguf"
    codec = f"qwen-tokenizer-12hz-{precision}.gguf"
    directory = f"{model.removesuffix('-native')}/native"
    ready_f16 = f"qwen-talker-0.6b-{variant}-F16.gguf"
    use_ready_f16 = precision_flag == "f16" and not convert and ready_pack_available(
        (f"{directory}/{ready_f16}", f"{directory}/{codec}"),
    )
    if use_ready_f16:
        talker = ready_f16
    with tempfile.TemporaryDirectory(prefix=".qwen-native-", dir=destination.parent) as staging:
        pack = Path(staging) / "pack"
        files = {f"{directory}/{name}": pack / name for name in (talker, codec)}
        if convert or not fetch_ready_pack(files):
            python = env_python(destination.parents[1] / ".setup", "hf", "huggingface-hub==0.36.0")
            run(python, Path(__file__).resolve(), "--download-assets", model, pack, talker, codec)
        dtype = "bf16+fp32" if talker_precision == "BF16" else "fp32"
        quant = "q8_0-talker" if q8 else "code-predictor-q8_0" if x86_custom else "none"
        if precision_flag:
            dtype, quant = dtype_quant(precision_flag)
            if precision_flag == "f16" and not use_ready_f16:
                talker = retype_gguf(destination.parents[1] / ".setup", pack / talker, ready_f16, "f16").name
            dtype = dtype + "+fp32-codec"
        if backend != "android":
            # The codec is named explicitly: the weights repository stores it once for Base and CustomVoice.
            options = {"codec": str(destination / codec)}
            if x86_custom:
                options["cp_quant"] = "q8_0"
            if backend == "cuda" and precision_flag == "f16":
                options["clamp_fp16"] = True
            # Requests spoken together: the precisions that passed with 8 users. F16 and 4-bit files did not.
            together = backend == "rocm" and precision_flag not in ("f16", "q4_k")  # CUDA: slower than one at a time on slow CPUs
            if together:
                options["max_batch"] = 8
            write_config(pack, destination, backend, name=model.removesuffix("-native"),
                         revision=QWEN_TTS_NATIVE_REVISION, dtype=dtype,
                         quant=quant,
                         plugin=model, filename=talker,
                         default_voice="ryan" if variant == "customvoice" else None,
                         options=options,
                         limits={"max_inflight": 8} if together else None)
        pack.rename(destination)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--download-kokoro":
        download("hexgrad/Kokoro-82M", KOKORO_REVISION, KOKORO_FILES, Path(sys.argv[2]))
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "--download-sano-gguf":
        download("ampixa/sanoTTS", SANO_REVISION, SANO_GGUF, Path(sys.argv[2]))
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "--download-vieneu-onnx":
        download_assets("vieneu", Path(sys.argv[2]), directories={"model": ("onnx_update/*",), "codec": None})
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "--download-vieneu-pytorch":
        download_assets("vieneu", Path(sys.argv[2]),
                        directories={"model": ("update/*", "config.json", "voices_v3_turbo.json", "speaker_encoder.onnx"),
                                     "codec-native": None})
        return 0
    if len(sys.argv) >= 4 and sys.argv[1] == "--download-assets":
        download_assets(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ASSET_SOURCES)
    parser.add_argument("--backend", choices=["cpu", "cuda", "rocm", "android", "metal", "vulkan"], default="cpu")
    parser.add_argument("--data-dir", type=Path, default=Path("packs"))
    parser.add_argument("--assets-only", action="store_true", help="verify and save publisher assets for manual conversion")
    parser.add_argument("--convert", action="store_true", help="use the local conversion recipe")
    parser.add_argument("--multilingual", action="store_true", help="Kokoro FP32 with the Japanese dictionary and eSpeak NG data")
    parser.add_argument("--public-nemo", action="store_true", help="prepare the public IndicConformer Hindi CTC CPU pack")
    parser.add_argument("--gguf", action="store_true", help="prepare the IndicConformer GGUF pack (ggml backend)")
    parser.add_argument("--whisper-checkpoint", type=Path, help="use the publisher's existing large-v3-turbo.pt file")
    parser.add_argument("--bf16-talker", action="store_true", help="Qwen3-TTS native CPU: the publisher's BF16 talker with F32 arithmetic")
    parser.add_argument("--precision", choices=PRECISIONS,
                        help="weight type of the pack (default: the model's shipped pack; see docs/build.md)")
    args = parser.parse_args()
    if args.multilingual and (args.model != "kokoro" or args.precision not in (None, "f32") or args.assets_only):
        parser.error("--multilingual applies to the Kokoro FP32 pack")
    if args.model in READY_TTS_EXTRAS and args.convert:
        parser.error(f"{args.model} uses an unchanged upstream GGUF")
    if args.model in QWEN_TTS_NATIVE_VARIANTS and args.backend == "vulkan" and not args.assets_only:
        parser.error("native Qwen3-TTS uses --backend cpu, cuda, rocm, metal or android")
    if args.precision:
        if args.model in ASR_PRECISION_MODELS and not args.assets_only:
            os.execv(sys.executable, [sys.executable, str(Path(__file__).with_name("get_asr_model.py")), *sys.argv[1:]])
        if args.model not in PRECISION_RECIPES or args.assets_only or args.public_nemo:
            parser.error(f"--precision applies to {', '.join(sorted(PRECISION_RECIPES | ASR_PRECISION_MODELS))} packs")
        if args.model == "indic":
            args.gguf = True  # only the GGUF pack has a weight type to choose
        if args.precision == "f16" and args.model in QWEN_TTS_PUBLISHER:
            print("get_model: warning: the audio.cpp Qwen3-TTS talker overflows in F16 on the CPU route; the pack builds, "
                  "its first request returns 503 'Qwen3 TTS sampler has no finite logits' (use bf16, or the -native pack for f16)",
                  file=sys.stderr)
    if args.public_nemo and (args.model != "indic" or args.backend != "cpu" or args.assets_only):
        parser.error("--public-nemo requires indic, --backend cpu, and pack conversion")
    if args.whisper_checkpoint and (args.model != "whisper" or args.assets_only):
        parser.error("--whisper-checkpoint requires Whisper pack conversion")
    if args.bf16_talker and (args.model not in QWEN_TTS_NATIVE_VARIANTS or args.backend != "cpu" or args.assets_only):
        parser.error("--bf16-talker requires a qwen3-tts-*-native pack with --backend cpu")
    target = "assets" if args.assets_only else args.backend
    if args.bf16_talker:
        target = "cpu-bf16"
    if args.public_nemo:
        target = "cpu-nemo"
    if args.gguf:
        if args.model != "indic" or args.assets_only or args.public_nemo:
            parser.error("--gguf requires indic and pack conversion")
        target = f"gguf-{args.backend}"
    if args.precision:
        target = f"{target}-{args.precision}"
    if args.multilingual:
        target = f"{target}-multilingual"
    destination = args.data_dir.resolve() / args.model / target
    try:
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"{destination} already exists; choose another --data-dir for a fresh pack")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if args.public_nemo:
            indic_public_nemo_pack(destination)
        elif args.gguf:
            indic_gguf_pack(args.backend, destination, args.precision, convert=args.convert)
        elif args.model in QWEN_TTS_NATIVE_VARIANTS and not args.assets_only:
            qwen_tts_native(args.model, args.backend, destination, args.bf16_talker, args.precision,
                            convert=args.convert)
        elif args.model in READY_TTS_EXTRAS and not args.assets_only:
            if args.backend == "vulkan":
                raise ValueError(f"{args.model} has no Vulkan SDK setup")
            download_extra_tts(args.model, args.backend, destination)
        elif args.assets_only:
            with tempfile.TemporaryDirectory(prefix=".assets-", dir=destination.parent) as staging:
                assets = Path(staging) / "assets"
                fetch_snapshot(destination.parents[1] / ".setup", args.model, assets)
                assets.rename(destination)
        else:
            recipe, backends = CONVERTERS.get(args.model, (None, ()))
            if args.backend not in backends:
                raise ValueError(f"manual conversion needed for {args.model} on {args.backend}; see docs/build.md")
            if (args.model in NATIVE_X64_CPU_PACKS and args.backend == "cpu" and not args.convert
                    and sys.platform == "linux" and platform.machine() == "x86_64"
                    and ready_pack_available((NATIVE_X64_CPU_PACKS[args.model][0],))):
                download_native_x64_cpu(args.model, destination)
            elif args.model == "kokoro" and not args.convert:
                download_kokoro(args.backend, destination, args.precision or "f32", multilingual=args.multilingual)
            elif args.model == "kokoro":
                kokoro(args.backend, destination, args.precision, multilingual=args.multilingual)
            elif (args.model == "whisper" and not args.convert and not args.whisper_checkpoint
                  and ((args.precision or "f16") in WHISPER_READY or ready_pack_available(
                      (f"whisper/whisper-large-v3-turbo-{args.precision}.gguf",)))):
                download_whisper(args.backend, destination, args.precision or "f16")
            elif args.whisper_checkpoint or args.model == "whisper":
                whisper(args.backend, destination, args.whisper_checkpoint, args.precision)
            elif args.model == "wan" and args.backend == "android":
                if args.convert or args.precision not in (None, "q4_k"):
                    raise ValueError("Android Wan uses the ready Q4_K_S pack. To convert locally, prepare the Q4 CPU pack on the host.")
                download_wan_q4(args.backend, destination)
            elif (args.model == "wan" and not args.convert and
                  ((args.backend == "metal" and args.precision in (None, "q4_k")) or
                   (os.name == "nt" and args.backend == "cuda" and args.precision == "q4_k"))):
                download_wan_q4(args.backend, destination)
            elif args.model == "wan" and args.precision == "bf16" and not args.convert:
                wan_precision(args.backend, destination, args.precision, ready=True)
            elif args.model == "wan":
                wan(args.backend, destination, args.precision, convert=args.convert)
            elif args.model == "qwen-image-2.1":
                ready = not args.convert and (args.precision in (None, "bf16") or ready_pack_available(
                    (f"qwen-image-2.1/{args.precision}/transformer.gguf",)))
                qwen_image(args.backend, destination, args.precision, ready=ready)
            elif args.model == "flux":
                flux(args.backend, destination, args.precision, convert=args.convert)
            elif args.model == "ltx":
                ltx(args.backend, destination, args.precision, convert=args.convert)
            elif args.model in GGML_TTS_PACKS and args.convert:
                ggml_tts_pack(args.model, args.backend, destination, args.precision, convert=True)
            elif args.model == "turbo":
                turbo(args.backend, destination, args.precision, convert=args.convert)
            elif args.precision:
                recipe(args.backend, destination, args.precision)
            else:
                recipe(args.backend, destination)
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        print(f"get_model: {error}", file=sys.stderr)
        return 1
    print(destination)
    if not args.assets_only and args.backend != "android":
        print(f"Server configuration: {destination / 'server.json'}")
    return 0


if __name__ == "__main__":
    clean_up_downloads_on_termination()
    sys.exit(main())
