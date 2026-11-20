"""The catalog of installable image models.

A model is not just a transformer file: it comes with a text encoder, a VAE, and a
graph shape that only fits that architecture. So the unit the user installs is a
*bundle*, and every bundle declares a *family* — the thing `flux_client` dispatches
its workflow graphs on.

Nothing here is downloaded at startup any more (it used to be, in run.sh). The user
picks a bundle in the UI and the app fetches it; see `flux_client.install_bundle`.
"""
import os
import shutil
from pathlib import Path

from . import settings

_RUNTIME = Path(__file__).resolve().parent.parent / "flux_runtime"
COMFY_DIR = _RUNTIME / "ComfyUI"
MODELS_DIR = COMFY_DIR / "models"

# Where each kind of file lives. These are ComfyUI's own search paths: it looks for
# text encoders in both models/text_encoders and models/clip, and for diffusion
# models in both models/unet and models/diffusion_models (folder_paths.py:26-27).
UNET_DIR = MODELS_DIR / "unet"
CLIP_DIR = MODELS_DIR / "clip"
TE_DIR = MODELS_DIR / "text_encoders"
VAE_DIR = MODELS_DIR / "vae"
LORA_DIR = MODELS_DIR / "loras"
# The two directories the control preprocessors load from. Both are ComfyUI search
# paths already (folder_paths.py:57 and :61) — the nodes look models up by folder name,
# so these are the only places their files can go.
#
# Neither is scanned by `flux_client.list_unets`, which reads UNET_DIR alone. That is
# what keeps a depth estimator or a pose checkpoint out of the model picker: they are
# not transformers and must never be offered as one.
GEOM_DIR = MODELS_DIR / "geometry_estimation"
CKPT_DIR = MODELS_DIR / "checkpoints"

_DIRS = {"unet": UNET_DIR, "clip": CLIP_DIR, "text_encoders": TE_DIR, "vae": VAE_DIR,
         "loras": LORA_DIR, "geometry_estimation": GEOM_DIR, "checkpoints": CKPT_DIR}

FAMILY_FLUX1 = "flux1"
FAMILY_FLUX2 = "flux2"
FAMILY_FLUX3 = "flux3"
FAMILY_QWEN = "qwen"
FAMILY_WAN = "wan"

ROLE_CREATE = "create"
ROLE_EDIT = "edit"
ROLE_ANIMATE = "animate"

# Every bundle key that names a transformer file. Wan 2.2 is a mixture of experts: two
# transformers that run in *one* graph, one after the other, rather than FLUX.1's two
# that split by role. So the list is not "unet + unet_edit" any more, and the lookups
# below must agree on it — they used to spell the pair out separately, which is how a
# third key could be invisible to one of them and not the other.
_EXPERT_KEYS = ("unet", "unet_edit", "unet_low")

# Shards land here while a merge runs, not in the model dirs — ComfyUI scans those and
# would offer a half-written encoder as a loadable file.
STAGING_DIR = MODELS_DIR / ".shards"

# --------------------------------------------------------------------------- #
# Groups
# --------------------------------------------------------------------------- #
# How the Image Models panel organises the catalog: one section per model line, in
# display order. Every bundle names its `group`. A bundle with `quant_of` is a
# quantized build of another bundle in the same group (its *parent*, the unquantized
# release) and is listed in a dropdown under that parent rather than beside it.
GROUPS = [
    {"id": "flux3-klein", "title": "FLUX 3 Image Klein",
     "blurb": "Black Forest Labs' newest distilled model. Every quantized build takes "
              "the same LoRAs as the unquantized one."},
    {"id": "flux2-dev", "title": "FLUX.2 [dev]",
     "blurb": "The full-size FLUX.2 — highest fidelity, heaviest to run. Its quantized "
              "builds bring it within reach of 24 GB cards and take the same LoRAs."},
    {"id": "flux2-klein-9b", "title": "FLUX.2 [klein] 9B",
     "blurb": "Distilled 9B FLUX.2: 8 steps, conditions on Qwen3-8B. Every quantized "
              "build takes the same LoRAs as the unquantized one."},
    {"id": "flux2-klein-4b", "title": "FLUX.2 [klein] 4B",
     "blurb": "The smallest FLUX.2: distilled 4B, conditions on Qwen3-4B. Its LoRAs are "
              "not interchangeable with 9B's, but work on every 4B build."},
    {"id": "qwen-image", "title": "Qwen-Image",
     "blurb": "Alibaba's 20B create + edit pairs — best at legible text in images. Each "
              "quantized build is a matched pair at one level and takes the same LoRAs."},
    {"id": "wan22", "title": "Wan 2.2 (video)",
     "blurb": "Image-to-video. Quantized builds shrink both experts together."},
]

KLEIN_GROUPS = ("flux2-klein-9b", "flux2-klein-4b")

# --------------------------------------------------------------------------- #
# Quantized builds
# --------------------------------------------------------------------------- #
# Every base model has a ladder of quantized builds, each published as single files:
# GGUF conversions (unsloth, city96, QuantStack) plus the publisher's or ComfyUI's own
# fp8/int8 safetensors. NVFP4 is left out (it only runs fast on Blackwell), so are
# sharded files (UNETLoader takes one file), so is an F16 GGUF beside a BF16 one, and so
# are builds whose card makes no ComfyUI claim.
#
# All of them are straight conversions: tensor names are the bf16 checkpoint's own,
# so a LoRA trained for the unquantized model binds to every build of it
# (`flux_client._unet_width`/`_unet_blocks` read the same numbers off a GGUF header as
# off a safetensors one). That is what `quant_of` encodes, and `lora_base` reads it.
#
# The encoder is paired by tier: down to Q6_K a build keeps the high-tier encoder and
# Q5 and below get the low-tier one, so the pair keeps shrinking together. Either can
# be swapped in the encoder picker afterwards.
#
# Each ladder lists (quant, {expert key: (repo, path)}, GB per expert), in quality
# order — that is also the order `_default_for` picks in, so the best installed build
# is the default. A few K_S files are larger than their K_M sibling; that is upstream's
# packing, and the list stays in quality order regardless.

# Repos that need an accepted licence and a token. A build is gated if any file it
# downloads is.
_GATED_REPOS = {
    "black-forest-labs/FLUX.2-klein-9B",
    "black-forest-labs/FLUX.2-klein-9b-fp8",
    "black-forest-labs/flux-3-image-klein-comfy",
    "black-forest-labs/FLUX.2-dev",
}

_HIGH_TIER = ("BF16", "Q8_0", "fp8", "fp8mixed", "fp8_scaled", "int8", "Q6_K")

_QUANT_NOTES = {
    "BF16": "GGUF at bf16 — the unquantized weights, but memory-mapped read-only, so it "
            "loads on machines with less RAM than the safetensors release needs.",
    "Q8_0": "8-bit GGUF (blocks of 32 with a scale each).",
    "fp8": "Black Forest Labs' own fp8 build (safetensors). Stored in 8 bits; Ampere "
           "and older GPUs compute it in bf16.",
    "fp8mixed": "ComfyUI's fp8 build (safetensors), with the most sensitive layers kept "
                "at higher precision.",
    "fp8_scaled": "ComfyUI's scaled fp8 build (safetensors). Ampere and older GPUs "
                  "compute it in bf16.",
    "int8": "Black Forest Labs' own int8 build (ConvRot, safetensors) — the release "
            "meant for smaller cards. Its text encoder is int8 too.",
    "Q6_K": "6-bit K-quant GGUF.",
    "UD-Q5_K_XL": "unsloth's dynamic 5-bit GGUF — sensitive layers kept at higher "
                  "precision.",
    "Q5_K_M": "5-bit K-quant GGUF, medium.",
    "Q5_K_S": "5-bit K-quant GGUF, small.",
    "Q5_1": "5-bit legacy GGUF (with offset).",
    "Q5_0": "5-bit legacy GGUF.",
    "UD-Q4_K_XL": "unsloth's dynamic 4-bit GGUF — sensitive layers kept at higher "
                  "precision. unsloth's recommended build.",
    "Q4_K_M": "4-bit K-quant GGUF, medium.",
    "Q4_K_S": "4-bit K-quant GGUF, small.",
    "Q4_1": "4-bit legacy GGUF (with offset).",
    "Q4_0": "4-bit legacy GGUF.",
    "UD-Q3_K_XL": "unsloth's dynamic 3-bit GGUF — sensitive layers kept at higher "
                  "precision.",
    "Q3_K_M": "3-bit K-quant GGUF, medium.",
    "Q3_K_S": "3-bit K-quant GGUF, small.",
    "UD-Q2_K_XL": "unsloth's dynamic 2-bit GGUF — the smallest build, for very small "
                  "cards.",
    "Q2_K": "2-bit K-quant GGUF — the smallest build, for very small cards.",
}


def _resources(t_gb: float, e_gb: float, mmapped: bool, parked_gb: float | None = None,
               extra_gb: float = 3) -> dict:
    """Recommended system resources for a transformer + encoder pair. Estimates.

    `vram_gb` keeps both resident (fastest); `min_vram_gb` relies on ComfyUI offloading
    one while the other runs. A GGUF is mapped read-only into page cache, so system RAM
    only has to hold whichever model is parked; a safetensors file is mapped privately
    and counts in full (see the ENOMEM note on [klein] 9B Q8_0's origin, git a738e3f).

    `t_gb` is the transformer that is resident at once. A two-expert bundle (Qwen's
    create + edit, Wan's high + low noise) only ever holds one, but parks both in RAM:
    `parked_gb` is that total. `extra_gb` is activations — Wan's 81 frames at 720p need
    far more than an image does.
    """
    parked = t_gb if parked_gb is None else parked_gb
    ram = max(t_gb, e_gb) + 6 if mmapped else parked + e_gb + 6
    return {"vram_gb": round(t_gb + e_gb + extra_gb), "min_vram_gb": round(max(t_gb, e_gb) + 2),
            "ram_gb": round(ram)}


def _quant_variants(parent: dict, ladder: list, enc_hi: tuple, enc_lo: tuple, *,
                    id_prefix: str, name: str, vae: tuple | None = None,
                    id_suffix: dict | None = None, extra_gb: float = 3,
                    hi_tier: tuple = _HIGH_TIER) -> list[dict]:
    """Every quantized build of `parent` as a catalog bundle.

    `ladder`: (quant, {expert key: (repo, path)}, GB per expert). `enc_hi`/`enc_lo`:
    (repo, path, GB) — or None for the low tier when there is nothing smaller worth
    pairing. `vae` overrides the parent's VAE file spec, given with the GB it adds.
    `id_suffix` maps a quant to the id suffix it shipped with, so settings keyed on an
    existing id (encoder, LoRAs) survive. `hi_tier` is the quants that keep `enc_hi`.
    """
    vae_spec, vae_gb = vae if vae else (
        next(f for f in parent["files"] if f[2] == "vae"), 0.35)
    vae_file = vae_spec[3] if len(vae_spec) > 3 else os.path.basename(vae_spec[1])
    labels = parent.get("unet_labels") or {}
    out = []
    for quant, experts, t_gb in ladder:
        enc = enc_hi if quant in hi_tier or not enc_lo else enc_lo
        enc_repo, enc_path, e_gb = enc
        files = [(repo, path, "unet") for repo, path in experts.values()]
        files += [(enc_repo, enc_path, "text_encoders"), vae_spec]
        names = {k: os.path.basename(p) for k, (_, p) in experts.items()}
        gguf_t = all(n.lower().endswith(".gguf") for n in names.values())
        suffix = (id_suffix or {}).get(quant, quant.lower())
        b = {
            "id": f"{id_prefix}-{suffix}",
            "label": f"{name} — {quant}",
            "family": parent["family"],
            "group": parent["group"],
            "quant_of": parent["id"],
            "quant": quant,
            "roles": list(parent["roles"]),
            "blurb": _QUANT_NOTES[quant],
            "size_gb": round(t_gb * len(experts) + e_gb + vae_gb, 1),
            **_resources(t_gb, e_gb, mmapped=gguf_t,
                         parked_gb=t_gb * len(experts), extra_gb=extra_gb),
            "gated": any(f[0] in _GATED_REPOS for f in files),
            **names,
            # A .gguf loads through UnetLoaderGGUF and ignores this; an fp8/int8 file is
            # already quantized and must not be cast again.
            "weight_dtype": "default",
            "clip": os.path.basename(enc_path),
            "vae": vae_file,
            "files": files,
        }
        if labels:
            b["unet_labels"] = {names[k]: f"{labels[parent[k]]} — {quant}"
                                for k in names if parent.get(k) in labels}
        for key in ("edit_encode", "ref_method"):
            if key in parent:
                b[key] = parent[key]
        out.append(b)
    return out


# --------------------------------------------------------------------------- #
# [klein] ladders
# --------------------------------------------------------------------------- #
# unsloth's GGUF conversions and BFL's own fp8. The VAE is byte-identical across 4B and
# 9B (sha256 ca70d220…), which is why every klein bundle saves it under the one filename.
#
# (quant, file in the repo, transformer GB).
_KLEIN_QUANTS = {
    "9b": [
        ("BF16", "flux-2-klein-9b-BF16.gguf", 18.16),
        ("Q8_0", "flux-2-klein-9b-Q8_0.gguf", 10.25),
        ("fp8", "flux-2-klein-9b-fp8.safetensors", 9.43),
        ("Q6_K", "flux-2-klein-9b-Q6_K.gguf", 7.87),
        ("Q5_K_M", "flux-2-klein-9b-Q5_K_M.gguf", 7.02),
        ("Q5_K_S", "flux-2-klein-9b-Q5_K_S.gguf", 6.94),
        ("Q5_1", "flux-2-klein-9b-Q5_1.gguf", 7.25),
        ("Q5_0", "flux-2-klein-9b-Q5_0.gguf", 6.71),
        ("Q4_K_M", "flux-2-klein-9b-Q4_K_M.gguf", 5.67),
        ("Q4_K_S", "flux-2-klein-9b-Q4_K_S.gguf", 5.83),
        ("Q4_1", "flux-2-klein-9b-Q4_1.gguf", 6.16),
        ("Q4_0", "flux-2-klein-9b-Q4_0.gguf", 5.62),
        ("Q3_K_M", "flux-2-klein-9b-Q3_K_M.gguf", 4.77),
        ("Q3_K_S", "flux-2-klein-9b-Q3_K_S.gguf", 4.69),
        ("Q2_K", "flux-2-klein-9b-Q2_K.gguf", 3.40),
    ],
    "4b": [
        ("BF16", "flux-2-klein-4b-BF16.gguf", 7.75),
        ("Q8_0", "flux-2-klein-4b-Q8_0.gguf", 4.30),
        ("fp8", "flux-2-klein-4b-fp8.safetensors", 4.07),
        ("Q6_K", "flux-2-klein-4b-Q6_K.gguf", 3.41),
        ("Q5_K_M", "flux-2-klein-4b-Q5_K_M.gguf", 3.07),
        ("Q5_K_S", "flux-2-klein-4b-Q5_K_S.gguf", 3.05),
        ("Q5_1", "flux-2-klein-4b-Q5_1.gguf", 3.15),
        ("Q5_0", "flux-2-klein-4b-Q5_0.gguf", 2.92),
        ("Q4_K_M", "flux-2-klein-4b-Q4_K_M.gguf", 2.60),
        ("Q4_K_S", "flux-2-klein-4b-Q4_K_S.gguf", 2.58),
        ("Q4_1", "flux-2-klein-4b-Q4_1.gguf", 2.69),
        ("Q4_0", "flux-2-klein-4b-Q4_0.gguf", 2.46),
        ("Q3_K_M", "flux-2-klein-4b-Q3_K_M.gguf", 2.12),
        ("Q3_K_S", "flux-2-klein-4b-Q3_K_S.gguf", 2.10),
        ("Q2_K", "flux-2-klein-4b-Q2_K.gguf", 1.83),
    ],
}

# Qwen3 encoder GGUFs per [klein] size: repo, then (high tier, low tier) as (file, GB).
_KLEIN_ENCODERS = {
    "9b": ("unsloth/Qwen3-8B-GGUF", ("Qwen3-8B-Q8_0.gguf", 8.71), ("Qwen3-8B-Q4_K_M.gguf", 5.03)),
    "4b": ("unsloth/Qwen3-4B-GGUF", ("Qwen3-4B-Q8_0.gguf", 4.28), ("Qwen3-4B-Q4_K_M.gguf", 2.50)),
}
_KLEIN_VAE_GB = 0.17


def _klein_variants(parent: dict, size: str) -> list[dict]:
    """Every quantized build of [klein] `size` ("9b"/"4b")."""
    enc_repo, (hi, hi_gb), (lo, lo_gb) = _KLEIN_ENCODERS[size]
    name = size.upper()
    ladder = [(q, {"unet": (f"black-forest-labs/FLUX.2-klein-{size}-fp8" if q == "fp8"
                            else f"unsloth/FLUX.2-klein-{name}-GGUF", f)}, gb)
              for q, f, gb in _KLEIN_QUANTS[size]]
    return _quant_variants(
        parent, ladder, (enc_repo, hi, hi_gb), (enc_repo, lo, lo_gb),
        id_prefix=f"flux2-klein-{size}", name=f"FLUX.2 [klein] {name}",
        # Every build fetches the VAE from unsloth's open mirror, even beside BFL's
        # gated bf16 release — the same file, under the same name.
        vae=((f"unsloth/FLUX.2-klein-{name}", "vae/diffusion_pytorch_model.safetensors",
              "vae", "flux2-klein-vae.safetensors"), _KLEIN_VAE_GB),
        # Q8_0 keeps the id it shipped with; settings (encoder, LoRAs) are keyed on it.
        id_suffix={"Q8_0": "q8", "BF16": "bf16-gguf"})


# --------------------------------------------------------------------------- #
# FLUX 3 Image Klein ladder
# --------------------------------------------------------------------------- #
# unsloth's GGUFs (their own "UD" dynamic quants interleaved with the plain K-quants)
# and BFL's int8 from the same ComfyUI packaging the bf16 release comes from. The int8
# encoder rides on the low tier. Every build is gated regardless: the encoders and the
# VAE only ship in BFL's repo.
_FLUX3_GGUF = "unsloth/flux-3-image-klein-GGUF"
_FLUX3_COMFY = "black-forest-labs/flux-3-image-klein-comfy"
_FLUX3_LADDER = [
    ("BF16", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-BF16.gguf")}, 11.10),
    ("Q8_0", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-Q8_0.gguf")}, 6.09),
    ("int8", {"unet": (_FLUX3_COMFY,
                       "diffusion_models/flux3-image-klein-int8-convrot.safetensors")}, 5.83),
    ("Q6_K", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-Q6_K.gguf")}, 4.80),
    ("UD-Q5_K_XL", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-UD-Q5_K_XL.gguf")}, 4.48),
    ("Q5_K_M", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-Q5_K_M.gguf")}, 4.22),
    ("UD-Q4_K_XL", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-UD-Q4_K_XL.gguf")}, 3.93),
    ("Q4_K_M", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-Q4_K_M.gguf")}, 3.67),
    ("UD-Q3_K_XL", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-UD-Q3_K_XL.gguf")}, 3.28),
    ("Q3_K_M", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-Q3_K_M.gguf")}, 3.01),
    ("UD-Q2_K_XL", {"unet": (_FLUX3_GGUF, "flux-3-image-klein-UD-Q2_K_XL.gguf")}, 2.62),
]
_FLUX3_ENC_HI = (_FLUX3_COMFY, "text_encoders/qwen3vl_4b_bf16.safetensors", 8.88)
_FLUX3_ENC_LO = (_FLUX3_COMFY, "text_encoders/qwen3vl_4b_int8_convrot.safetensors", 4.86)
# BFL's int8 release is a pair — an int8 transformer meant to run beside the int8
# encoder on a small card — so int8 takes the low tier here despite its bit width.
_FLUX3_HIGH_TIER = tuple(q for q in _HIGH_TIER if q != "int8")


# --------------------------------------------------------------------------- #
# FLUX.2 [dev] ladder
# --------------------------------------------------------------------------- #
# city96's GGUFs (the conversion city96's ComfyUI-GGUF is written against) and
# ComfyUI's fp8mixed. The bf16 Mistral encoder is 35.6 GB — bigger than the Q8
# transformer — so even the high tier pairs with ComfyUI's fp8 one, and Q5 and below
# take unsloth's Q4_K_M GGUF of the same Mistral Small 3.2 (the encoder city96's card
# links; ComfyUI-GGUF reads it as `llama` arch).
#
# The VAE is ComfyUI's ungated copy, saved under its own name: FLUX 3's bundle already
# saves a *different* file as `flux2-vae.safetensors`, and BFL's own `ae.safetensors`
# (the bf16 parent's) is gated, which would gate every build here for no reason.
_DEV_GGUF = "city96/FLUX.2-dev-gguf"
_DEV_COMFY = "Comfy-Org/Flux-2-Dev"
_DEV_LADDER = [
    ("BF16", 64.45), ("Q8_0", 35.00), ("fp8mixed", 35.46), ("Q6_K", 27.40),
    ("Q5_K_M", 24.06), ("Q5_K_S", 23.22), ("Q5_1", 25.19), ("Q5_0", 23.22),
    ("Q4_K_M", 20.08), ("Q4_K_S", 19.30), ("Q4_1", 21.26), ("Q4_0", 19.30),
    ("Q3_K_M", 15.96), ("Q3_K_S", 15.78), ("Q2_K", 12.86),
]
_DEV_LADDER = [
    (q, {"unet": (_DEV_COMFY, "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors")
         if q == "fp8mixed" else (_DEV_GGUF, f"flux2-dev-{q}.gguf")}, gb)
    for q, gb in _DEV_LADDER
]
_DEV_ENC_HI = (_DEV_COMFY, "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors",
               18.03)
_DEV_ENC_LO = ("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
               "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf", 14.33)
_DEV_VAE = ((_DEV_COMFY, "split_files/vae/flux2-vae.safetensors", "vae",
             "flux2-dev-vae-comfy.safetensors"), 0.34)


# --------------------------------------------------------------------------- #
# Qwen-Image ladders
# --------------------------------------------------------------------------- #
# A Qwen bundle ships a create *and* an edit transformer, so every build is a matched
# pair at one quant level from one publisher — unsloth's, which is the only one with
# both halves of both generations. The encoder stays ComfyUI's fp8 Qwen2.5-VL at every
# tier: a GGUF of it needs a separate mmproj file for the vision tower, and without it
# the edit half silently loses its reference images.
#
# (quant, create GB, edit GB).
_QWEN_QUANTS = ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_1", "Q5_0",
                "Q4_K_M", "Q4_K_S", "Q4_1", "Q4_0", "Q3_K_M", "Q3_K_S", "Q2_K")
_QWEN_2512_GB = {
    "BF16": (40.87, 40.87), "Q8_0": (22.35, 22.35), "Q6_K": (17.95, 17.95),
    "Q5_K_M": (15.40, 15.40), "Q5_K_S": (14.30, 14.38), "Q5_1": (15.39, 15.39),
    "Q5_0": (14.40, 14.40), "Q4_K_M": (13.30, 12.84), "Q4_K_S": (12.32, 12.47),
    "Q4_1": (12.84, 12.84), "Q4_0": (11.85, 11.85), "Q3_K_M": (9.01, 9.92),
    "Q3_K_S": (9.28, 9.27), "Q2_K": (7.74, 7.74),
}
_QWEN_1_GB = {
    "BF16": (40.87, 40.87), "Q8_0": (22.35, 21.76), "Q6_K": (17.18, 17.95),
    "Q5_K_M": (15.40, 15.40), "Q5_K_S": (14.30, 14.35), "Q5_1": (15.39, 15.39),
    "Q5_0": (14.40, 14.40), "Q4_K_M": (12.84, 12.84), "Q4_K_S": (12.33, 12.27),
    "Q4_1": (12.84, 12.84), "Q4_0": (11.85, 11.85), "Q3_K_M": (9.01, 9.01),
    "Q3_K_S": (8.76, 9.10), "Q2_K": (7.74, 6.82),
}


def _qwen_variants(parent: dict, create: tuple, edit: tuple, sizes: dict,
                   id_prefix: str, name: str) -> list[dict]:
    """`create`/`edit`: (repo, filename prefix). The encoder is the parent's."""
    enc = next(f for f in parent["files"] if f[2] == "text_encoders")
    ladder = []
    for q in _QWEN_QUANTS:
        c_gb, e_gb = sizes[q]
        ladder.append((q, {"unet": (create[0], f"{create[1]}-{q}.gguf"),
                           "unet_edit": (edit[0], f"{edit[1]}-{q}.gguf")},
                       max(c_gb, e_gb)))
    out = _quant_variants(parent, ladder, (enc[0], enc[1], 9.38), None,
                          id_prefix=id_prefix, name=name)
    # Disk is the two real sizes, not twice the larger one.
    for b, q in zip(out, _QWEN_QUANTS):
        b["size_gb"] = round(sum(sizes[q]) + 9.38 + 0.25, 1)
    return out


# --------------------------------------------------------------------------- #
# Wan 2.2 ladder
# --------------------------------------------------------------------------- #
# QuantStack's GGUFs, both experts per level, and ComfyUI's fp8_scaled pair. There is
# no BF16 GGUF, and QuantStack ships Q4_0/Q4_1 for the low-noise expert only — half a
# model — so those levels are out. Q5 and below pair with ComfyUI's fp8 umt5.
_WAN_GGUF = "QuantStack/Wan2.2-I2V-A14B-GGUF"
_WAN_COMFY = "Comfy-Org/Wan-2.2"
_WAN_LADDER = [
    ("Q8_0", 15.41), ("fp8_scaled", 14.29), ("Q6_K", 12.00), ("Q5_K_M", 10.79),
    ("Q5_K_S", 10.14), ("Q5_1", 11.02), ("Q5_0", 10.31), ("Q4_K_M", 9.65),
    ("Q4_K_S", 8.75), ("Q3_K_M", 7.18), ("Q3_K_S", 6.52), ("Q2_K", 5.30),
]
_WAN_LADDER = [
    (q, {"unet": (_WAN_COMFY, "split_files/diffusion_models/"
                              "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"),
         "unet_low": (_WAN_COMFY, "split_files/diffusion_models/"
                                  "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors")}
     if q == "fp8_scaled" else
     {"unet": (_WAN_GGUF, f"HighNoise/Wan2.2-I2V-A14B-HighNoise-{q}.gguf"),
      "unet_low": (_WAN_GGUF, f"LowNoise/Wan2.2-I2V-A14B-LowNoise-{q}.gguf")}, gb)
    for q, gb in _WAN_LADDER
]
_WAN_ENC_LO = (_WAN_COMFY, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
               6.74)


# --------------------------------------------------------------------------- #
# Bundles
# --------------------------------------------------------------------------- #
# `files` are (repo, path-in-repo, dest-dir-key) with an optional 4th element: the name
# to save it under. That rename is not cosmetic — FLUX.2's VAE is also called
# `ae.safetensors` upstream and would overwrite FLUX.1's, which is a different VAE.
#
# `merges` rebuild a single loadable file from a repo that only ships a sharded one.
# Black Forest Labs publishes its text encoders in diffusers layout (2-10 shards) and
# ComfyUI's CLIPLoader takes one file, so we stitch the shards back together after the
# download; see `flux_client._merge_shards`. `embed` adds a non-weight tensor the
# encoder needs at load: Mistral's tokenizer, which ComfyUI reads out of the checkpoint
# as `tekken_model` and which BFL's own repo doesn't carry.
#
# `unet`/`clip`/`vae` name the files the graphs load. `weight_dtype` is what UNETLoader
# is told, and it is per-bundle because the right answer differs: "default" keeps a
# checkpoint at the precision it shipped in, which is what an already-quantized or
# small-enough one wants — casting it again (as the size heuristic for user-added models
# would) only degrades it. A checkpoint too big for the card says so explicitly instead.
#
# These are the unquantized releases. `BUNDLES` (below) is this list with each one's
# quantized ladder inserted right after it.
_BASE_BUNDLES = [
    # FLUX 3 is its own family, not a FLUX.2 variant, although ComfyUI derives its model
    # class from Flux2 and it decodes through the same 128-channel VAE. The graph is
    # different where it matters: a plain KSampler on euler/simple (the timestep shift
    # is baked into ComfyUI's Flux3 config, so there is no Flux2Scheduler), no
    # FluxGuidance (the distilled checkpoint has no guidance embedding), and a
    # Qwen3-VL-4B encoder that loads only under CLIP type `flux3`.
    #
    # From BFL's ComfyUI packaging, not the reference repo (flux-3-image-klein). Those
    # are the same distilled weights, but the reference repo ships its encoder in
    # diffusers layout, which is the re-keying trap FLUX.2 [dev]'s encoder hit (below).
    # The packaging's files load as they are. bf16 throughout: the repo's int8/nvfp4
    # variants exist for 8 GB cards and Blackwell, and on this GPU they only cost quality.
    {
        "id": "flux3-klein",
        "group": "flux3-klein",
        "label": "FLUX 3 Image Klein — from Black Forest Labs",
        "family": FAMILY_FLUX3,
        "roles": [ROLE_CREATE, ROLE_EDIT],
        "blurb": ("BFL's newest distilled model: 16 steps, no guidance, and edits or "
                  "combines up to 10 reference images. Gated: accept the licence (FLUX "
                  "Kommunity — non-commercial, or under $5M revenue) on HuggingFace and "
                  "save a token first. Full bf16."),
        "size_gb": 20.3,
        "vram_gb": 31,
        "min_vram_gb": 13,
        "ram_gb": 26,
        "gated": True,
        "unet": "flux3-image-klein-bf16.safetensors",
        "weight_dtype": "default",
        "clip": "qwen3vl_4b_bf16.safetensors",
        "vae": "flux2-vae.safetensors",
        "files": [
            ("black-forest-labs/flux-3-image-klein-comfy",
             "diffusion_models/flux3-image-klein-bf16.safetensors", "unet"),
            ("black-forest-labs/flux-3-image-klein-comfy",
             "text_encoders/qwen3vl_4b_bf16.safetensors", "text_encoders"),
            # Not the same file as either FLUX.2 bundle's VAE, which are saved under their
            # own names, so this one keeps the upstream name without colliding.
            ("black-forest-labs/flux-3-image-klein-comfy",
             "vae/flux2-vae.safetensors", "vae"),
        ],
    },
    {
        "id": "flux2-dev-bfl",
        "group": "flux2-dev",
        "label": "FLUX.2 [dev] — from Black Forest Labs",
        "family": FAMILY_FLUX2,
        "roles": [ROLE_CREATE, ROLE_EDIT],
        "blurb": ("The full bf16 release, straight from Black Forest Labs. Gated: accept "
                  "the licence on HuggingFace and save a token first. 100 GB on disk — "
                  "the weights are cast to fp8 at load to fit the GPU."),
        "size_gb": 100.4,
        "vram_gb": 46,
        # Estimate: the 64 GB transformer is mapped in full before the fp8 cast.
        "min_vram_gb": 34,
        "ram_gb": 96,
        "gated": True,
        "unet": "flux2-dev.safetensors",
        # 64 GB of bf16 will not fit a 46 GB card. fp8 is native on Ada/Hopper, so cast
        # on load rather than spilling the transformer to system RAM.
        "weight_dtype": "fp8_e4m3fn",
        "clip": "mistral_3_small_flux2_bf16.safetensors",
        "vae": "flux2-dev-vae.safetensors",
        "files": [
            ("black-forest-labs/FLUX.2-dev", "flux2-dev.safetensors", "unet"),
            # Renamed: upstream calls it ae.safetensors, same as FLUX.1's very different VAE.
            ("black-forest-labs/FLUX.2-dev", "ae.safetensors", "vae", "flux2-dev-vae.safetensors"),
            # The encoder comes from ComfyUI's packaging, not BFL's own text_encoder/
            # shards, even though the transformer beside it is first-party.
            #
            # BFL publishes the encoder in HuggingFace's multimodal layout, naming its
            # tensors `language_model.model.…` / `vision_tower.…`. ComfyUI identifies an
            # encoder purely by tensor name (`detect_te_model`) and every FLUX.2 case is
            # keyed off a flattened `model.layers.0.…`, with a prefix remap only for
            # `model.language_model.` — the other ordering. So a faithful stitch of the
            # shards produces a file ComfyUI cannot recognise: it silently falls back to
            # a default CLIP-L and the run dies deep in the sampler with a 768-vs-15360
            # matmul. This build is the same weights, re-keyed (and pruned to the 30
            # layers FLUX.2 actually taps), which is what the loader expects.
            ("Comfy-Org/flux2-dev",
             "split_files/text_encoders/mistral_3_small_flux2_bf16.safetensors",
             "text_encoders"),
        ],
    },
    {
        "id": "flux2-klein-9b",
        "group": "flux2-klein-9b",
        "label": "FLUX.2 [klein] 9B — from Black Forest Labs",
        "family": FAMILY_FLUX2,
        "roles": [ROLE_CREATE, ROLE_EDIT],
        "blurb": ("The distilled 9B FLUX.2, straight from Black Forest Labs. Gated: accept "
                  "the licence on HuggingFace and save a token first. Far lighter than "
                  "[dev] and runs in bf16 with no quantization."),
        "size_gb": 34.7,
        "vram_gb": 32,
        "min_vram_gb": 20,
        "ram_gb": 40,
        "gated": True,
        "unet": "flux-2-klein-9b.safetensors",
        "weight_dtype": "default",
        # klein conditions on Qwen3-8B, not [dev]'s Mistral. ComfyUI's flux2 CLIP type
        # detects which from the checkpoint, so the loader needs no help — but the two
        # encoders are not interchangeable.
        "clip": "qwen_3_8b_flux2.safetensors",
        "vae": "flux2-klein-vae.safetensors",
        "files": [
            ("black-forest-labs/FLUX.2-klein-9B", "flux-2-klein-9b.safetensors", "unet"),
            ("black-forest-labs/FLUX.2-klein-9B", "vae/diffusion_pytorch_model.safetensors",
             "vae", "flux2-klein-vae.safetensors"),
        ],
        "merges": [
            {
                "repo": "black-forest-labs/FLUX.2-klein-9B",
                "shards": [f"text_encoder/model-{i:05d}-of-00004.safetensors"
                           for i in range(1, 5)],
                "key": "text_encoders",
                "out": "qwen_3_8b_flux2.safetensors",
                "shards_gb": 16.4,
                # Qwen3's tokenizer ships inside ComfyUI, so nothing to embed.
                "embed": None,
            },
        ],
    },
    # The bf16 [klein] 9B above loads only on a machine with more RAM than its 16.9 GiB
    # transformer: safetensors maps it privately, and with no swap the kernel refuses
    # the mapping outright (ENOMEM). Its GGUF builds (`_LADDERS`) are mapped read-only,
    # so they live in page cache and don't count against RAM — Q8_0 runs on 16 GB.
    #
    # [klein] 4B, unquantized. ComfyUI's single-file packaging: the transformer and a
    # ready-to-load Qwen3-4B encoder, so unlike 9B nothing needs stitching. Ungated.
    {
        "id": "flux2-klein-4b",
        "label": "FLUX.2 [klein] 4B — from Black Forest Labs",
        "family": FAMILY_FLUX2,
        "group": "flux2-klein-4b",
        "roles": [ROLE_CREATE, ROLE_EDIT],
        "blurb": ("The distilled 4B FLUX.2 in full bf16 — the lightest FLUX.2, still "
                  "creating and editing with multiple reference images. Ungated — no "
                  "HuggingFace token needed."),
        "size_gb": 16.0,
        **_resources(7.75, 8.04, mmapped=False),
        "gated": False,
        "unet": "flux-2-klein-4b.safetensors",
        "weight_dtype": "default",
        "clip": "qwen_3_4b.safetensors",
        "vae": "flux2-klein-vae.safetensors",
        "files": [
            ("Comfy-Org/Flux-2-Klein-4B",
             "split_files/diffusion_models/flux-2-klein-4b.safetensors", "unet"),
            ("Comfy-Org/Flux-2-Klein-4B",
             "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders"),
            ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors",
             "vae", "flux2-klein-vae.safetensors"),
        ],
    },
    # Qwen splits create and edit across two separately fine-tuned checkpoints of one
    # 20B architecture — the same shape FLUX.1 had, where dev created and Kontext
    # edited. So a Qwen bundle ships both: `unet` creates, `unet_edit` edits, and
    # `_default_for` picks between them by role. One install covers every image mode.
    #
    # They are paired by generation, not mixed: the December text-to-image refresh
    # (2512) goes with the December edit model (2511, the newest edit release — there
    # is no "Edit 2512"), and the August originals go together. Both transformers in a
    # bundle share its text encoder and VAE, which is why a 50 GB bundle is two 20 GB
    # transformers plus ~10 GB of parts, not two 30 GB models.
    #
    # `unet_labels` names them apart in the picker. Without it both rows render the
    # bundle's label and read as one model behaving differently per tab.
    #
    # `edit_encode` names the node that turns the instruction *and* the reference images
    # into conditioning, and applies to `unet_edit` alone. Qwen does not use
    # ReferenceLatent: the encode node takes the images directly, tokenizes them for the
    # VL encoder and VAE-encodes them as references itself, so the whole `_conditioning`
    # chain collapses into one node. The generations differ — 2511 takes up to three
    # images through the "Plus" node, the original takes one — which is why the class is
    # named per bundle rather than assumed.
    #
    # `ref_method` is how multiple references are laid out; 2511 wants
    # "index_timestep_zero" and ships that in its own template. Pinned rather than left
    # to ComfyUI's checkpoint-sniffed default (model_detection.py:823) for the same
    # reason `flux_client.REF_METHOD` is: an upgrade must not silently change it.
    {
        "id": "qwen-image-2512",
        "group": "qwen-image",
        "label": "Qwen-Image 2512 + Edit 2511 — fp8",
        "family": FAMILY_QWEN,
        "roles": [ROLE_CREATE, ROLE_EDIT],
        "blurb": ("Alibaba's 20B model, December refresh — both halves. The best there is "
                  "at rendering legible text inside an image, English and Chinese alike, "
                  "and the edit half takes up to three reference images at once. Ungated — "
                  "no HuggingFace token needed. Two 20 GB transformers: one loads at a "
                  "time, so it needs no more VRAM than either alone."),
        "size_gb": 50.6,
        # Estimate: one fp8 transformer resident (20.4 GB) plus activations at Qwen's
        # native 1328x1328. Only ever one at a time — ComfyUI evicts the create half
        # before loading the edit half — and the 9.4 GB encoder is a separate load it
        # evicts too. Measure on real hardware and correct this.
        "vram_gb": 28,
        "min_vram_gb": 23,
        "ram_gb": 36,
        "gated": False,
        "unet": "qwen_image_2512_fp8_e4m3fn.safetensors",
        "unet_edit": "qwen_image_edit_2511_fp8mixed.safetensors",
        "unet_labels": {
            "qwen_image_2512_fp8_e4m3fn.safetensors": "Qwen-Image 2512",
            "qwen_image_edit_2511_fp8mixed.safetensors": "Qwen-Image Edit 2511",
        },
        # Both are already quantized — the create half plain fp8, the edit half fp8mixed,
        # which deliberately keeps some layers higher. Casting either again would only
        # degrade it, the same reasoning FLUX.2's checkpoint gets.
        "weight_dtype": "default",
        # Qwen conditions on Qwen2.5-VL-7B, and both halves share the one encoder.
        # ComfyUI's `qwen_image` CLIP type reads it directly, so unlike FLUX.2's
        # encoders there is nothing to stitch or re-key.
        "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "vae": "qwen_image_vae.safetensors",
        "edit_encode": "TextEncodeQwenImageEditPlus",
        "ref_method": "index_timestep_zero",
        # Qwen publishes diffusers-sharded weights (Qwen/Qwen-Image-2512 and
        # Qwen/Qwen-Image-Edit-2511); these are ComfyUI's single-file repackages of the
        # same releases, which is what CLIPLoader and UNETLoader take. Same arrangement
        # as the Wan bundle below.
        "files": [
            ("Comfy-Org/Qwen-Image_ComfyUI",
             "split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors", "unet"),
            ("Comfy-Org/Qwen-Image-Edit_ComfyUI",
             "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors", "unet"),
            ("Comfy-Org/Qwen-Image_ComfyUI",
             "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"),
            ("Comfy-Org/Qwen-Image_ComfyUI",
             "split_files/vae/qwen_image_vae.safetensors", "vae"),
        ],
    },
    {
        "id": "qwen-image",
        "group": "qwen-image",
        "label": "Qwen-Image + Edit — fp8",
        "family": FAMILY_QWEN,
        "roles": [ROLE_CREATE, ROLE_EDIT],
        "blurb": ("The original August 2025 pair, superseded by the December one above — "
                  "the same architecture, retrained. Worth installing only to compare the "
                  "two. Its edit half takes one reference image rather than three. Shares "
                  "the encoder and VAE with 2512, so it costs ~41 GB once that is in."),
        # The whole bundle. `needed_gb` subtracts whatever 2512 already put on disk, so
        # the button shows only what is actually outstanding.
        "size_gb": 50.5,
        "vram_gb": 28,
        "min_vram_gb": 23,
        "ram_gb": 36,
        "gated": False,
        "unet": "qwen_image_fp8_e4m3fn.safetensors",
        "unet_edit": "qwen_image_edit_fp8_e4m3fn.safetensors",
        "unet_labels": {
            "qwen_image_fp8_e4m3fn.safetensors": "Qwen-Image",
            "qwen_image_edit_fp8_e4m3fn.safetensors": "Qwen-Image Edit",
        },
        "weight_dtype": "default",
        "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "vae": "qwen_image_vae.safetensors",
        # The original edit model predates the "Plus" node: one image input, and no
        # multi-reference layout to choose because there is only ever one reference.
        "edit_encode": "TextEncodeQwenImageEdit",
        "ref_method": None,
        "files": [
            ("Comfy-Org/Qwen-Image_ComfyUI",
             "split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors", "unet"),
            ("Comfy-Org/Qwen-Image-Edit_ComfyUI",
             "split_files/diffusion_models/qwen_image_edit_fp8_e4m3fn.safetensors", "unet"),
            ("Comfy-Org/Qwen-Image_ComfyUI",
             "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"),
            ("Comfy-Org/Qwen-Image_ComfyUI",
             "split_files/vae/qwen_image_vae.safetensors", "vae"),
        ],
    },
    {
        "id": "wan22-i2v-a14b-fp16",
        "group": "wan22",
        "label": "Wan 2.2 I2V A14B — fp16",
        "family": FAMILY_WAN,
        "roles": [ROLE_ANIMATE],
        "blurb": ("Turns one image into a 5-second 720p video. Two 14B expert "
                  "transformers: the first lays down motion, the second sharpens it. "
                  "Ungated — no HuggingFace token needed. Needs a very large card."),
        "size_gb": 68.8,
        # Estimate: one 28.6 GB expert resident at a time (ComfyUI evicts the high-noise
        # one before loading the low-noise one) + the 11.4 GB encoder + activations for
        # 81 frames at 720p. Measure on real hardware and correct this.
        "vram_gb": 80,
        "min_vram_gb": 31,
        "ram_gb": 75,
        "gated": False,
        # The two experts run in one graph, so `unet_low` is not `unet_edit`: that key
        # means "the transformer for the *edit role*" and `_default_for` reads it as a
        # role split. Wan's split is temporal and both experts serve `animate`. Naming
        # the high-noise one `unet` keeps it the bundle's canonical handle, so every
        # lookup that resolves a model by filename works unmodified; `unet_low` stays a
        # detail the graph builder reads back off the bundle.
        "unet": "wan2.2_i2v_high_noise_14B_fp16.safetensors",
        "unet_low": "wan2.2_i2v_low_noise_14B_fp16.safetensors",
        # fp16 is native on this hardware and the checkpoint is already fp16 — the size
        # heuristic for user-added models would cast it to fp8, which is a real loss
        # here and unnecessary on a card this big.
        "weight_dtype": "default",
        "clip": "umt5_xxl_fp16.safetensors",
        "vae": "wan_2.1_vae.safetensors",
        "files": [
            ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
             "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors", "unet"),
            ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
             "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors", "unet"),
            ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
             "split_files/text_encoders/umt5_xxl_fp16.safetensors", "text_encoders"),
            ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
             "split_files/vae/wan_2.1_vae.safetensors", "vae"),
        ],
    },
]


def _wan_variants(parent: dict) -> list[dict]:
    enc = next(f for f in parent["files"] if f[2] == "text_encoders")
    # Wan's activations (81 frames at 720p) dwarf an image's; the parent's 80 GB
    # recommendation is two-thirds of that.
    return _quant_variants(parent, _WAN_LADDER, (enc[0], enc[1], 11.37), _WAN_ENC_LO,
                           id_prefix="wan22-i2v-a14b", name="Wan 2.2 I2V A14B",
                           extra_gb=40)


# Each base bundle's quantized builds, by parent id.
_LADDERS = {
    "flux3-klein": lambda p: _quant_variants(
        p, _FLUX3_LADDER, _FLUX3_ENC_HI, _FLUX3_ENC_LO, id_prefix="flux3-klein",
        name="FLUX 3 Image Klein", hi_tier=_FLUX3_HIGH_TIER),
    "flux2-dev-bfl": lambda p: _quant_variants(
        p, _DEV_LADDER, _DEV_ENC_HI, _DEV_ENC_LO, id_prefix="flux2-dev",
        name="FLUX.2 [dev]", vae=_DEV_VAE),
    "flux2-klein-9b": lambda p: _klein_variants(p, "9b"),
    "flux2-klein-4b": lambda p: _klein_variants(p, "4b"),
    "qwen-image-2512": lambda p: _qwen_variants(
        p, ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512"),
        ("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511"),
        _QWEN_2512_GB, "qwen-image-2512", "Qwen-Image 2512 + Edit 2511"),
    "qwen-image": lambda p: _qwen_variants(
        p, ("unsloth/Qwen-Image-GGUF", "qwen-image"),
        ("unsloth/Qwen-Image-Edit-GGUF", "qwen-image-edit"),
        _QWEN_1_GB, "qwen-image", "Qwen-Image + Edit"),
    "wan22-i2v-a14b-fp16": _wan_variants,
}

BUNDLES = [b for parent in _BASE_BUNDLES
           for b in (parent, *_LADDERS.get(parent["id"], lambda p: [])(parent))]

_BY_ID = {b["id"]: b for b in BUNDLES}


def base_unet(name: str) -> str:
    """The unquantized file a quantized build's transformer stands in for — the
    parent bundle's file under the same expert key. Anything else is its own base.

    Per-file defaults (Qwen's steps and cfg) are keyed on the parent's filenames, and
    a Q4 Edit 2511 must get 2511's settings, not the create defaults an unknown name
    falls back to.
    """
    base = os.path.basename(name or "")
    b = bundle_of_unet(base)
    if not b or not b.get("quant_of"):
        return base
    parent = _BY_ID.get(b["quant_of"]) or {}
    for key in _EXPERT_KEYS:
        if b.get(key) == base and parent.get(key):
            return parent[key]
    return base

# --------------------------------------------------------------------------- #
# Control preprocessors
# --------------------------------------------------------------------------- #
# The models that turn a source image into a *control map* — the depth map or pose
# skeleton a control generation conditions on. Deliberately not bundles: a bundle is a
# transformer plus the encoder and VAE that make it samplable, and dispatches a graph
# family. These have no family, serve no role, and are never picked as a model; they
# are one file each, loaded by one preprocess graph. Giving them their own registry
# keeps them out of `BUNDLES`, which is what every model-facing lookup iterates.
#
# `kind` is the control map they produce and is the key the rest of the app uses. Canny
# has no entry here on purpose — ComfyUI's `Canny` node is pure kornia, so edge control
# needs no weights at all and is always available.
PREPROCESSORS = [
    {
        "id": "depth-anything-3",
        "kind": "depth",
        "label": "Depth Anything 3 (Mono, Large)",
        "note": "Encodes the whole scene in 3-D — a chair, a closet top, a subject's "
                "contact with them, and which limb is in front. The strongest single "
                "control for poses that interact with something.",
        "size_gb": 1.4,
        "files": [("Comfy-Org/Depth-Anything-3",
                   "geometry_estimation/depth_anything_3_mono_large.safetensors",
                   "geometry_estimation")],
    },
    {
        "id": "sdpose",
        "kind": "pose",
        "label": "SDPose (whole body)",
        "note": "An OpenPose skeleton: limb configuration only, nothing about the "
                "scene. Pairs with depth rather than replacing it.",
        "size_gb": 2.6,
        "files": [("Comfy-Org/SDPose",
                   "checkpoints/sdpose_wholebody_fp16.safetensors", "checkpoints")],
    },
]

_BY_KIND = {p["kind"]: p for p in PREPROCESSORS}

# Every control map the app can build, in the order the UI offers them. Depth leads
# because it is the one that solves the hard cases; canny needs no download and so has
# no PREPROCESSORS entry to be ordered by.
CONTROL_KINDS = ("depth", "canny", "pose")


def preprocessor(kind: str) -> dict | None:
    """The model a control kind needs, or None if it needs no weights (canny)."""
    return _BY_KIND.get(kind or "")


def preprocessor_file(kind: str) -> Path | None:
    """Where that model's single file lives on disk."""
    p = preprocessor(kind)
    return file_path(p["files"][0]) if p else None


def preprocessor_installed(kind: str) -> bool:
    """Whether a control kind can run right now. Kinds with no model are always ready."""
    path = preprocessor_file(kind)
    return True if path is None else path.exists()


def get_preprocessor(pid: str) -> dict:
    for p in PREPROCESSORS:
        if p["id"] == pid:
            return p
    raise ValueError(f"Unknown control preprocessor '{pid}'.")


def is_klein(bundle: dict | None) -> bool:
    """Whether a bundle is any build of FLUX.2 [klein] (9B or 4B, any precision) —
    they share the distilled step count and guidance."""
    return bool(bundle) and bundle.get("group") in KLEIN_GROUPS


def lora_base(bundle: dict | None) -> str | None:
    """The bundle id LoRAs are made for: a quantized build's parent, else itself.
    Every build sharing one `lora_base` takes the same adapters."""
    if not bundle:
        return None
    return bundle.get("quant_of") or bundle["id"]


def get(bundle_id: str) -> dict:
    b = _BY_ID.get(bundle_id or "")
    if not b:
        raise ValueError(f"Unknown model '{bundle_id}'.")
    return b


def dest_dir(key: str) -> Path:
    return _DIRS[key]


def file_path(spec: tuple) -> Path:
    """Where a (repo, path-in-repo, dest-key[, save-as]) file lands on disk."""
    path, key = spec[1], spec[2]
    name = spec[3] if len(spec) > 3 else os.path.basename(path)
    return _DIRS[key] / name


def merges(bundle: dict) -> list[dict]:
    return bundle.get("merges") or []


def merge_out(m: dict) -> Path:
    """The single file a merge produces — what the graph actually loads."""
    return _DIRS[m["key"]] / m["out"]


def staging_dir(m: dict) -> Path:
    """Where this merge's shards sit until they've been stitched together."""
    return STAGING_DIR / m["out"].rsplit(".", 1)[0]


def shard_path(m: dict, path: str) -> Path:
    return staging_dir(m) / os.path.basename(path)


def pending_merges(bundle: dict) -> list[dict]:
    return [m for m in merges(bundle) if not merge_out(m).exists()]


def installed(bundle: dict) -> bool:
    return (all(file_path(f).exists() for f in bundle["files"])
            and not pending_merges(bundle))


def installed_bundles() -> list[dict]:
    return [b for b in BUNDLES if installed(b)]


def missing_files(bundle: dict) -> list[tuple]:
    return [f for f in bundle["files"] if not file_path(f).exists()]


def _catalog_bundle(base: str) -> dict | None:
    for b in BUNDLES:
        if base in {b.get(k) for k in _EXPERT_KEYS}:
            return b
    return None


def bundle_of_unet(name: str) -> dict | None:
    """The bundle a UNet filename belongs to, or None for a user-added model that
    borrows nothing (a FLUX.1 one, which runs on the shared FLUX1_SHARED parts).

    A downloaded FLUX.2 / FLUX 3 / Qwen finetune gets a *synthetic* bundle — see
    `custom_bundle` — so every lookup that reads an encoder, VAE or LoRA base off the
    bundle works on it unchanged.
    """
    base = os.path.basename(name or "")
    b = _catalog_bundle(base)
    if b:
        return b
    rec = custom_record(base)
    return custom_bundle(base, rec) if rec and rec.get("base_bundle") else None


def label_of_unet(name: str) -> str:
    """The name to show for one transformer *file*.

    A bundle's label names the install rather than a file, which is the same thing
    only while a bundle ships one pickable transformer — as all of them currently do,
    so the label is normally the answer. A bundle that ships two (FLUX.1 was one: dev
    created, Kontext edited, and the picker listed them separately) can set
    `unet_labels` to name them apart. Without it both entries rendered the same
    string, and since the picker filters by role only one was ever on screen — so it
    read as a single model that behaved differently per tab, and a status line naming
    it said nothing about which file had actually run.
    """
    base = os.path.basename(name or "")
    b = bundle_of_unet(base)
    if not b:
        return base or "FLUX"
    return (b.get("unet_labels") or {}).get(base) or b["label"]


def is_primary(name: str, bundle: dict | None = None) -> bool:
    """Whether a UNet filename is a model a user can *pick*, rather than half of one.

    True for anything uncatalogued: a user-added transformer is a model in its own
    right. Only a bundle's second expert is not — Wan's low-noise half sits in
    models/unet like any other transformer, so a directory scan finds it and would
    offer it as a model. Picking it isn't meaningful; the graph loads both experts off
    the bundle regardless of which one was named.

    `bundle` is this name's bundle when the caller already has it, to save the lookup.
    """
    b = bundle if bundle is not None else bundle_of_unet(name)
    return not b or os.path.basename(name or "") != b.get("unet_low")


def bundle_rank(unet: str) -> int:
    """Where a UNet's bundle sits in BUNDLES, for sorting. User-added models sort
    last.

    BUNDLES is written in quality order, which is the order `flux_client._default_for`
    picks a default in. Sorting the model list by it too keeps "first in the list" and
    "what runs by default" the same model — they used to disagree (the list sorted
    alphabetically, so klein led it while dev was the default), which is how the UI
    ended up showing one model while another did the work.
    """
    b = _catalog_bundle(os.path.basename(unet or ""))
    return BUNDLES.index(b) if b else len(BUNDLES)


def unets_of(bundle: dict) -> list[str]:
    """Every transformer filename one bundle ships, in `_EXPERT_KEYS` order.

    One name for most bundles; Wan's two experts, or a role-split pair, come back
    together. Callers that need to act on a bundle's transformers — clearing the
    add-ons attached to them, say — go through this rather than spelling the keys out,
    which is how a third key once became visible to one lookup and not another.
    """
    return [bundle[k] for k in _EXPERT_KEYS if bundle.get(k)]


def unets() -> dict[str, dict]:
    """Every UNet filename the catalog knows about -> its bundle."""
    out = {}
    for b in BUNDLES:
        for key in _EXPERT_KEYS:
            if b.get(key):
                out[b[key]] = b
    return out


def family_of(unet: str) -> str:
    """The graph family a UNet loads under.

    User-added models (`flux_client.pull_unet`) aren't in the catalog: they land in
    models/unet and share FLUX.1's encoders, which is the only family we can build a
    graph for without knowing what they are.
    """
    rec = custom_record(unet)
    if rec:
        return rec["family"]
    b = bundle_of_unet(unet)
    return b["family"] if b else FAMILY_FLUX1


def roles_of(unet: str) -> list[str]:
    """Which modes a UNet can serve. FLUX.2 creates and edits; Wan only animates; a
    FLUX.1 UNet does one or the other.

    A catalogued bundle states its own roles, and that answer is authoritative — the
    filename heuristic below is scoped to FLUX.1 deliberately. It is the only family
    whose transformers genuinely split by role, and it's the only family a user-added
    model can land in (`family_of` says so). Letting the heuristic see every family
    meant a Wan file fell through it and came back as a *create* model.

    A downloaded model's roles were settled when it was added (`flux_client.
    pull_model`) and are read back from its record.
    """
    rec = custom_record(unet)
    if rec and rec.get("roles"):
        return list(rec["roles"])
    b = bundle_of_unet(unet)
    if b and b["family"] != FAMILY_FLUX1:
        edit_unet = b.get("unet_edit")
        if not edit_unet:
            return list(b["roles"])
        # A bundle whose transformers split by role states the *union* in `roles` —
        # that is what the install offers — but the two files are not interchangeable
        # and the picker has to say so per file, or a create-only transformer gets
        # offered for an edit it cannot do.
        #
        # The split is deliberately lopsided. The edit half keeps every role: its
        # encode node takes its images optionally, so with none attached it is a
        # perfectly good text-to-image model, and control (an edit-role op here) is
        # its job anyway. The create half loses `edit` — a plain CLIPTextEncode has
        # nowhere to put a source image, so an edit asked of it silently ignores the
        # picture and answers the prompt alone.
        if os.path.basename(unet or "") == edit_unet:
            return list(b["roles"])
        return [r for r in b["roles"] if r != ROLE_EDIT]
    # A user-added model: a Kontext transformer takes a ReferenceLatent and a plain dev
    # one ignores it, and the filename is the only signal we have for which it is.
    return [ROLE_EDIT] if "kontext" in os.path.basename(unet or "").lower() else [ROLE_CREATE]


def free_gb() -> float:
    """Free space where the weights land (created lazily, so walk up to a real dir)."""
    p = MODELS_DIR
    while not p.exists() and p != p.parent:
        p = p.parent
    return round(shutil.disk_usage(p).free / 1e9, 1)


def part_path(spec: tuple) -> Path:
    """The .part file an interrupted download of this file left behind."""
    p = file_path(spec)
    return p.with_name(p.name + ".part")


def needed_gb(bundle: dict) -> float:
    """Download size still outstanding for this bundle.

    Counts bytes already sitting in a half-finished `.part` too — they don't need to
    be fetched again (the download resumes), and they're already on the disk. Ignoring
    them made the disk check refuse a resumed install that would in fact have fit.
    """
    if installed(bundle):
        return 0.0
    have = 0
    for f in bundle["files"]:
        for p in (file_path(f), part_path(f)):
            if p.exists():
                have += p.stat().st_size
    for m in merges(bundle):
        out = merge_out(m)
        if out.exists():
            have += out.stat().st_size
            continue
        for s in m["shards"]:
            sp = shard_path(m, s)
            for p in (sp, sp.with_name(sp.name + ".part")):
                if p.exists():
                    have += p.stat().st_size
    return round(max(bundle["size_gb"] - have / 1e9, 0.0), 1)


def peak_gb(bundle: dict) -> float:
    """Free space the install needs at its high-water mark.

    A merge is the peak: its shards are still on disk while the stitched file is being
    written beside them, so that one encoder is briefly stored twice. Checking only the
    final footprint would green-light an install that runs the disk dry mid-merge.
    """
    extra = max((m["shards_gb"] for m in pending_merges(bundle)), default=0.0)
    return round(needed_gb(bundle) + extra, 1)


# --------------------------------------------------------------------------- #
# User-downloaded models
# --------------------------------------------------------------------------- #
# A model the user pulled from HuggingFace or CivitAI (`flux_client.pull_model`). Its
# header was read once at download time and the verdict stored in settings, keyed by
# filename; these lookups read it back.
#
# Only a FLUX.1 model is self-sufficient: its encoders and VAE are the shared files
# below, fetched on first use. A FLUX.2, FLUX 3 or Qwen finetune borrows the encoder
# and VAE of the catalog bundle it was trained from, which has to be installed.
FAMILY_LABELS = {FAMILY_FLUX1: "FLUX.1", FAMILY_FLUX2: "FLUX.2", FAMILY_FLUX3: "FLUX 3",
                 FAMILY_QWEN: "Qwen-Image"}

# FLUX.1's text encoders and VAE, shared by every FLUX.1 model the user adds. None of
# these repos is gated, so no token is needed. BFL's own copies of the VAE are (schnell
# included); Lumina 2 decodes through the same FLUX.1 VAE and ComfyUI's repackage of it
# ships the file openly.
FLUX1_SHARED = [
    ("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "clip"),
    ("comfyanonymous/flux_text_encoders", "t5xxl_fp16.safetensors", "clip"),
    ("Comfy-Org/Lumina_Image_2.0_Repackaged", "split_files/vae/ae.safetensors", "vae"),
]
FLUX1_SHARED_GB = 10.1


def custom_record(name: str) -> dict | None:
    return settings.get_custom_model(os.path.basename(name or ""))


def is_checkpoint(name: str) -> bool:
    """Whether this is an all-in-one checkpoint (transformer + encoders + VAE in one
    file), which lives in models/checkpoints and loads through CheckpointLoaderSimple."""
    rec = custom_record(name)
    return bool(rec) and rec.get("kind") == "checkpoint"


def model_path(name: str) -> Path:
    """Where a pickable model file lives: models/checkpoints for a registered
    all-in-one checkpoint, models/unet for everything else."""
    base = os.path.basename(name or "")
    return (CKPT_DIR if is_checkpoint(base) else UNET_DIR) / base


def _base_build(base_id: str) -> dict | None:
    """The installed build (parent or a quant) of a catalog model, parent first —
    whichever one is on disk supplies the encoder and VAE a finetune of it borrows."""
    for b in BUNDLES:
        if lora_base(b) == base_id and installed(b):
            return b
    return None


def custom_bundle(name: str, rec: dict) -> dict:
    """A bundle-shaped stand-in for a downloaded finetune of a catalog model.

    A copy of an installed build of its base — so `clip`, `vae`, `edit_encode` and the
    like are that build's — with the transformer swapped for this file. `quant_of`
    points at the base, so `lora_base` (and therefore LoRA compatibility) and
    `base_unet` (per-file step/cfg defaults) treat it as one more build of that model.
    `ready` is False while no build of the base is installed: the graph can't load
    without its encoder and VAE, and the UI says which one to install.
    """
    base_id = rec["base_bundle"]
    build = _base_build(base_id)
    src = build or _BY_ID.get(base_id) or {}
    b = {k: v for k, v in src.items() if k not in _EXPERT_KEYS and k != "unet_labels"}
    b.update({
        "id": f"custom:{name}",
        "label": name,
        "quant_of": base_id,
        "base_build": src.get("id"),
        "custom": True,
        "ready": build is not None,
        "files": [],
        "merges": [],
        "roles": list(rec.get("roles") or src.get("roles") or [ROLE_CREATE]),
        "unet": name,
        "weight_dtype": "default",
    })
    if rec.get("family") == FAMILY_QWEN and ROLE_EDIT in b["roles"]:
        b["unet_edit"] = name
    return b


def custom_ready(name: str) -> tuple[bool, str | None]:
    """(can it run now, what's missing) for a downloaded model."""
    rec = custom_record(name)
    if not rec:
        return True, None
    if rec.get("base_bundle"):
        if _base_build(rec["base_bundle"]):
            return True, None
        base = _BY_ID.get(rec["base_bundle"])
        return False, (base or {}).get("label", rec["base_bundle"])
    if rec.get("family") == FAMILY_FLUX1 and rec.get("kind") != "checkpoint":
        if any(not file_path(f).exists() for f in FLUX1_SHARED):
            return False, "FLUX.1 text encoders and VAE"
    return True, None
