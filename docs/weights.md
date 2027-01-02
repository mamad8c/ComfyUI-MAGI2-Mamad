# Which weights?

*Download* in *Load Model* shows two files by Alissonerdx on top:

| | 4 bits | 1.5 bits |
|---|---|---|
| Picture | the best | some fine detail is lost: at full size, hair and wool look slightly woven |
| Your SSD reads | 7 GB/s or more | less |
| Room, with everything else | 300 GB | 140 GB |
| Download at 100 Mbit/s | 6 hours 30 min | 3 hours |

4 bits are marked if your SSD is known to be fast enough and has the room. The others are under *Choose other files*. If you already have one of these files, you need no other.

| File | Size | From | Choose it |
|---|---|---|---|
| `magi2_w4a8_int.safetensors` | 275 GB | [Alissonerdx](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main) | for the best picture: 4 bits for every expert |
| `magi2_qtip_15_mix.safetensors` | 113 GB | Alissonerdx | for a slower SSD or a small disk |
| the same with [75% or 50% of the experts](workflows/fewer-experts.md), experimental | 88 or 62 GB | cut out of Alissonerdx's file by *Download* | if your disk has no room for it. The clips differ. With 50%, faces lose detail |
| `magi2_1-2-4bit.safetensors` | 318 GB | [Mamad8](https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit) | to set the precision yourself, from 1 to 4 bits, or for clips smaller than 896×512. With `quality` *full* in the sampler, every step takes 4 bits |
| `magi2_qtip_2bit.safetensors` | 137 GB | Alissonerdx | for 2 bits everywhere |
| [EntroPack](#entropack) | 114 to 217 GB | Alissonerdx | if you have it, or to mix sizes |
| [LatentFlow](#latentflow), experimental | 123 to 272 GB | Alissonerdx | if you have it: the folder `lf_progressive` |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot), experimental | 245 GB | mesmertech | if you have it: the folder with its 41 parts and index |

If you already have one of the [other public files](#other-files), it loads too.

`model` in *Load Model* on auto takes our file if it is there and complete. Otherwise it takes the smallest one, or one with 4 bits or more if the SSD reads 7 GB/s or more. A name you choose always wins. Leave `trunk` on auto.

With every file but ours, use 896×512 or larger: at 640×368, small faces break.

## How much longer do 4 bits take?

Every step reads more than twice as much from the SSD. Minutes from Run to the MP4 with 1.5 → 4 bits, calculated for 5 seconds at 896×512 in [6 steps](workflows/lora-6-steps.md), with 64 GB of RAM:

| Card | SSD 3.5 GB/s | 7 GB/s | 14 GB/s |
|---|---|---|---|
| RTX 5090 | 1.8 → 5.9 | 1.5 → 3.3 | 1.4 → 1.9 |
| RTX 4090 | 2.5 → 6.2 | 2.0 → 3.6 | 1.8 → 2.4 |
| RTX 5080 | 2.6 → 6.3 | 2.3 → 3.5 | 2.2 → 2.5 |
| RTX 4080 | 3.3 → 6.6 | 2.9 → 4.2 | 2.8 → 3.3 |
| RTX 3090 | 3.8 → 6.8 | 3.6 → 4.8 | 3.6 → 4.0 |
| RTX 4060 Ti, 16 GB | 5.7 → 8.2 | 5.5 → 6.4 | 5.5 → 6.1 |

In long clips the card sets the pace, and 4 bits cost little: the 30 seconds of the [main workflow](workflows/main.md) take 4.7 instead of 4.1 minutes on an RTX 5090, at 7 GB/s.

## Download

Press *Download* in *Load Model*. To get other weights later, right-click the node and choose *Download weights*. They go into ComfyUI's folder `models`, or one from `extra_model_paths.yaml`, and every file is checked.

Without a browser, with ComfyUI's Python (on Windows with ComfyUI portable, double-click `download_windows.bat` in the folder of these nodes):

```bash
python custom_nodes/ComfyUI-MAGI2-Mamad/download.py
```

`--yes` doesn't ask, `--weights w4a8` takes 4 bits, `--help` shows the rest. If Hugging Face is blocked where you live, set `HF_ENDPOINT` to a mirror, also for ComfyUI.

### By hand

Files that you have already can [stay where they are](faq.md#i-have-the-files-already-can-they-stay-where-they-are). Leave them out here. The second line fetches 4 bits. For 1.5, write `magi2_qtip_15_mix.safetensors` there, or another file of the table above.

```bash
cd models
hf download Alissonerdx/MAGI-2-ComfyUI magi2_w4a8_int.safetensors --local-dir diffusion_models
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors --local-dir text_encoders
curl -L --create-dirs -o vae/wan2.2_vae.safetensors https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors
curl -L --create-dirs -o magi2/ear_vae.pyt https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt
```

| File | Size | What it does |
|---|---|---|
| `magi2_w4a8_int` | 275 GB | MAGI-2. Put it on your fastest SSD; a link works |
| `qwen3.5_27b_w4a8_int` | 18.3 GB | reads the prompt |
| `wan2.2_vae` | 1.4 GB | makes the pictures |
| `ear_vae.pyt` | 0.6 GB | makes the sound |

Optional: the LoRA for [8 steps](workflows/lora-8-steps.md) or for [6 steps](workflows/lora-6-steps.md) (1.2 GB), the [refiner](workflows/refiner.md), and the [upscaler](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) for [*Small Steps*](workflows/small-steps.md), `wan2.2_latent_upscaler_v4_mamad8.safetensors` (234 MB). An experiment: our [LoRA for the sound](workflows/lora-8-steps.md#a-lora-for-the-sound) (123 MB).

## A text encoder you already have

Qwen3.5-27B works in *Text Encode* in all these forms. Put it into `models/text_encoders` or `models/magi2` and refresh the page.

| Form | What to choose | Example | Size |
|---|---|---|---|
| ComfyUI's W4A8 | the file | [Alissonerdx](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) | 18.3 GB |
| GGUF, Q2 to Q8, IQ4, BF16 | the file | [unsloth](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 16.7 GB as Q4_K_M |
| BF16, the original | the folder | [Qwen](https://huggingface.co/Qwen/Qwen3.5-27B) | 55.6 GB |
| FP8 | the folder | [Qwen](https://huggingface.co/Qwen/Qwen3.5-27B-FP8) | 30.9 GB |
| GPTQ | the folder | [Qwen](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4) | 30.3 GB |
| AWQ | the folder | [QuantTrio](https://huggingface.co/QuantTrio/Qwen3.5-27B-AWQ) | 21.9 GB |
| compressed-tensors, MLX | the folder | | |

- One layer at a time is read and unpacked on the card: about 2 GB there
- **GGUF with reference pictures or videos** also needs `mmproj-F16.gguf` from the same page, in the same folder
- IQ1 to IQ3 need the Python package `gguf`
- The same prompt and seed give another clip with another form
- **ComfyUI's own *Load CLIP***: connect it to `clip` of *Text Encode*. ComfyUI then keeps the encoder in RAM

## EntroPack

Put one [EntroPack file](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main), such as `entropack_2.3b_unified.safetensors`, into `models/diffusion_models` and choose it in *Load Model*. No extra Python packages are needed.

| Bits | 1.7 | 2 | 2.3 | 3 | 3.4 |
|---|---|---|---|---|---|
| Size | 114 GB | 131 GB | 149 GB | 190 GB | 213 GB |

**Per expert:** some experts get up to 5 bits, others only 1.2 to 1.6.

| Bits on average | 1.8 | 2.2 | 3 | 3.4 |
|---|---|---|---|---|
| Size | 124 GB | 147 GB | 193 GB | 217 GB |

They come in parts, and *Download* doesn't offer them yet. The first one, for example, in ComfyUI's folder `models`:

```bash
hf download Alissonerdx/MAGI-2-ComfyUI --include "entropack_perexpert_1.8b_sharded/*" --local-dir diffusion_models
```

Then refresh the page and choose the folder in *Load Model*. *EntroPack Mix* can't mix them.

**In parts:** keep all 41 files and `model.safetensors.index.json` in one folder under `models/diffusion_models` and choose the folder.

**Any size between 114 and 213 GB** (experimental): add the node *MAGI-2 Home EntroPack Mix*, enter how many GB the weights may have, press *Download*, then choose the mix in *Load Model*. Each layer comes from the largest size that fits, and what is left goes to the first and last layers. `layers` sets them by hand, such as `2-6:3.4, 33-37:3.4`. Parts that are on the same drive already are used again and take no space twice.

## Other files

Experimental. Keep all parts and `model.safetensors.index.json` in one folder under `models/diffusion_models` and choose the folder. A single file goes there as it is. The trunk is in the same files: leave `trunk` on auto.

| Weights | Size | Bits per expert weight |
|---|---|---|
| [QuIP E8P](https://huggingface.co/AtomicChat/MAGI-2-E8P-2bit) | 137 GB | 2 |
| [Q2](https://huggingface.co/huangserva/MAGI-2-Q2) | 135 GB | 2 |
| [SN-QTIP-LDLQ-258](https://huggingface.co/mesmertech/MAGI-2-SN-QTIP-LDLQ-258), [SN-QTIP-282](https://huggingface.co/mesmertech/MAGI-2-SN-QTIP-282) | 155, 190 GB | 2.3, 2.8 on average |
| W3A8 of [AtomicChat](https://huggingface.co/AtomicChat/MAGI-2-W3A8), [hletrd](https://huggingface.co/hletrd/MAGI-2-W3A8) | 215, 225 GB | 3 |
| [SN-LM-367](https://huggingface.co/mesmertech/MAGI-2-SN-LM-367) | 258 GB | 4 on average |
| W4A8 of [AtomicChat](https://huggingface.co/AtomicChat/MAGI-2-W4A8), [mesmertech](https://huggingface.co/mesmertech/MAGI-2-W4A8-ConvRot), [hletrd](https://huggingface.co/hletrd/MAGI-2-W4A8) | 275 to 283 GB | 4 |
| NVFP4 of [mesmertech](https://huggingface.co/mesmertech/MAGI-2-NVFP4), [DAGroup-PKU](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4), [hletrd](https://huggingface.co/hletrd/MAGI-2-NVFP4) | 272 to 298 GB | 4 |
| [SwiGLU-535](https://huggingface.co/mesmertech/MAGI-2-SwiGLU-535) | 276 GB | 4.3 |
| [INT8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT8-ConvRot) | 486 GB | 8 |
| [The original](https://huggingface.co/sand-ai/MAGI-2) | 965 GB | 16, rounded to 8 while it is read |

Every step reads all experts, except what stays in RAM and on the card, so the time depends above all on the size and your SSD. *Time Estimate* knows these files too.

The SN files sort the neurons of their experts, so a LoRA that also changes experts doesn't fit them.

Files of **MAGI-2-preview** are for an older, smaller network and can't be used here.

## LatentFlow

Experimental. Choose the folder `lf_progressive` in *Load Model* and leave `trunk` on auto. Keep the names and folders as they are on [Hugging Face](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/lf_progressive), under `models/diffusion_models` or `models/magi2`.

| Folders in `lf_progressive` | Size with the trunk | Bits per weight on auto |
|---|---|---|
| `lf_experts_ternary_sharded` | 123 GB | 1.6 |
| `lf_experts_2bit_sharded` | 146 GB | 2 |
| `lf_experts_2bit_sharded` and `lf_experts_2bit_to_4bit_sharded` | 272 GB | 2.25 |

The trunk is `magi2_lf_non_moe_w6a8.safetensors` (20 GB, counted above) or `magi2_lf_non_moe_bf16.safetensors` (37 GB). With both, auto takes BF16.

**Another mix:** write a number from 1.6 to 4 into `bits` of the sampler. At 2.25, the experts that did the most in the step before get 4 bits, all others 2. The first step has no step before it and takes 2 bits for all. 1.8 needs all three folders and reads more per step than 2.

## What is different

| | Our file | QTIP | 4-bit file |
|---|---|---|---|
| Bits per expert weight | 1.58 on average, chosen for every expert and step. 4 for all with `quality` *full* | 2 for all, or 1.5 and 2 in the Mix | 4 for all |
| `quality`, `bits`, `min_bits` | work | change nothing | change nothing |
| Read per step, with 32 GB of RAM | 80 to 90 GB, with *full* about 220 GB (calculated) | 114 GB, Mix 102 GB | 250 GB |
| 5 seconds at 896×512 on an RTX 4090 with 61 GB of RAM | 3 min 45 s | 4 min 32 s | — |
| The same on an RTX 5090 limited to 24 GB, with 32 GB of RAM | 2 min 11 s | — | 5 min 31 s |

`quality`, `bits` and `min_bits` have no effect on EntroPack either.

After a change to other weights, the same seed gives another clip.
