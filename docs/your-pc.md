# Which settings for my PC?

Leave the settings as they are: the nodes adapt to your card, RAM and SSD. You choose the workflow and the size, by your card.

## What to take

| Card memory | Workflow | Longest clip in one go, with 32 GB of RAM ¹ |
|---|---|---|
| 8 GB | [8 steps](workflows/lora-8-steps.md), with `size` *small* in *Empty Latent* | 12 seconds |
| 12 GB | [The main workflow](workflows/main.md), or [1280×720](workflows/720p.md) | 30 seconds at 896×512, 21 at 1280×720 |
| 16 GB or more | the same | 30 seconds at 1280×720 |

¹ What fits, calculated at 12.5 frames per second, if other programs use little of the card and the RAM. At most 30 seconds: longer clips in one go show coloured stains. [*Scenes*](workflows/scenes.md) makes longer films. [More RAM and sizes](#the-longest-clip)

The rest of your PC:

| You have | What to do |
|---|---|
| 16 or 24 GB of RAM | Close the browser and other large programs. [More](#less-than-32-gb-of-ram) |
| an SSD with 7 GB/s or more, and 300 GB free | Take the weights with [4 bits](weights.md): more fine detail |
| a slow SSD: the [report](reference/report.md) shows how long the card waited for it | Take 8 steps, or make several clips in one run. [More](#a-slow-ssd) |
| less than 140 GB free on the SSD | Press *Download* in *Load Model*: if another drive has room, it offers that one. [Which weights?](weights.md) |
| a card with 8 GB | Close other programs that use the card before you press Run. If they take 1.5 GB, no clip fits, by calculation |
| a card with up to 20 GB | Keep `trunk_layers` in *Load Model* at -1. Layers that do not fit on the card then wait in RAM |
| a card with 48 GB or more | *Load Model* moves ComfyUI's other models off the card before each clip. If they fit beside MAGI-2, switch off `unload_models`, and they need not load again |

**The time on your PC:** [Time Estimate](workflows/time-estimate.md) calculates it before you press Run. [*Choose Quality*](workflows/text-to-video.md#fast-good-or-best) shows it for Fast, Good and Best.

## Your card

How long 5 seconds of video took, from Run to the finished MP4:

| Card memory | Card | RAM | 640×368, 8 steps | 896×512, 16 steps | 1280×720, 16 steps |
|---|---|---|---|---|---|
| 8 GB | RTX 5090 ¹ | 32 GB | 1 min 54 s | — | — |
| 12 GB | RTX 5090 ¹ | 32 GB | 1 min 46 s | — | — |
| 16 GB | RTX 5090 ¹ | 32 GB | 1 min 43 s | — | — |
| 20 GB | RTX 4000 Ada | 71 GB | — | 9 min 26 s | 23 min 3 s |
| 24 GB | RTX PRO 4000 | 24 GB | — | 5 min 54 s | 16 min 6 s |
| 24 GB | RTX 4090 | 61 GB | — | 3 min 45 s | 7 min 43 s |
| 24 GB | RTX 5090 ¹ | 32 GB | — | 2 min 11 s | 5 min 15 s |
| 32 GB | RTX 5090 | 60 GB | — | 2 min 4 s | — |
| 48 GB | A40 | 50 GB | — | 8 min 11 s | — |

¹ Limited to this memory. A slower card takes longer.

All with an SSD at 6.4 GB/s or more, a [slower one](#a-slow-ssd) takes longer. With [8 steps](workflows/lora-8-steps.md), 896×512 took 1 min 24 s instead of 2 min 4 s on the RTX 5090 with 32 GB. 1280×720 in [8 steps, the first ones smaller](workflows/720p.md#faster), took 2 min 1 s there. [All times](results.md#clips)

## Less than 32 GB of RAM

24 GB are enough, also at 1280×720. 16 GB were enough for 5 seconds at 640×368. Layers that do not fit in RAM are read from the SSD in every step.

- Close large programs, such as the browser. You can open ComfyUI's page on another device.
- To keep RAM for other programs, enter in `max_ram_gb` of *Load Model* how much ComfyUI may use in all. The nodes divide it by themselves. 0: all that is free.

What this means for 5 seconds at 896×512, calculated with 6.5 GB for the system and ComfyUI:

| RAM | Card | Layers read from the SSD in every step | RAM for weights |
|---|---|---|---|
| 16 GB | 12 GB | nearly all | 5 GB |
| 16 GB | 16 GB | most, about 34 of 40 (QTIP Mix: 24) | 5 GB |
| 16 GB | 24 GB | 11 (QTIP Mix: none) | 5 GB |
| 24 GB | 12 GB | 25 (QTIP Mix: 15) | 13 GB |
| 24 GB | 16 GB | 13 (QTIP Mix: none) | 13 GB |
| 24 GB | 24 GB | none | 10 GB |
| 32 GB | 12 GB | 4 (QTIP Mix: none) | 21 GB |
| 32 GB | 16 GB or more | none | 18 GB |

By calculation, the text encoder takes about 1 GB of RAM and is gone before the steps begin. The finished pictures need 0.4 GB.

With QTIP Mix, 4-bit and EntroPack, the nodes write about 19 GB to ComfyUI's user folder for this, once, and need 29 GB of free space there.

**Experimental, if the RAM is still too short:** choose `trunk_from_ssd` *more* in *Load Model*. It saves up to 2 GB of RAM.

## A slow SSD

With 32 GB of RAM, every step reads 80 to 90 GB of experts, the parts of the model that it needs. So on a fast card, the SSD sets the pace: the same RTX 5090, limited to 24 GB, took 2 min 11 s with an SSD at 11.4 GB/s and 6 min 56 s at 3.5 GB/s, for 5 seconds at 896×512 in 16 steps.

What helps:

1. Look in the BIOS whether the slot of your NVMe SSD runs at x4. It costs nothing, and raised 1.7 GB/s to 3.3 on one PC with an RTX 5090.
2. Move the weights, such as `magi2_1-2-4bit.safetensors`, to your fastest SSD and leave a link in `models/diffusion_models`. If you took 4 bits, [1.5 bits](weights.md) read less than half as much.
3. Take [8 steps](workflows/lora-8-steps.md) instead of 16. The clip reads less in all.
4. Make [several clips in one run](workflows/several-clips.md). They share the reading: four took 2 min 11 s each at 3.5 GB/s.
5. Add RAM. It holds experts, so fewer are read.

**If the GB/s in the log fall during a clip,** the SSD is too hot. A heat sink helps. So does a copy of the weights on a second SSD: the nodes then read from both. Switch it on once, with ComfyUI's Python in the folder of these nodes: `python engine/replicas.py FILE COPY`.

A smaller picture hardly helps, because the same experts are read.

## The longest clip

What fits, calculated: seconds at 12.5 frames per second, if other programs use 0.5 GB of the card and 4 GB of RAM. At 25 frames per second, expect about half. At most 30 seconds: longer clips in one go show coloured stains. [*Scenes*](workflows/scenes.md) makes longer films.

| Card | RAM | 1280×720 | 896×512 | 640×368 |
|---|---|---|---|---|
| 8 GB | 16 GB | 1 | 4 | 9 |
| 8 GB | 32 GB | 2 | 6 | 12 |
| 12 GB | 16 GB | 6 | 12 | 25 |
| 12 GB | 32 GB | 21 | 30 | 30 |
| 16 GB | 16 GB | 11 | 23 | 30 |
| 16 GB | 32 GB or more | 30 | 30 | 30 |
| 24 GB | 16 GB | 22 | 30 | 30 |
| 24 GB | 32 GB or more | 30 | 30 | 30 |
| 32 GB | 16 GB or more | 30 | 30 | 30 |

**A clip that fits can still take more than an hour.** 16 steps of 30 seconds at 1280×720 take about 83 minutes on an RTX 5090, by calculation. [The workflow for 30 seconds](workflows/30-seconds.md) took 10 min 39 s.

## How the nodes use your memory

Before each clip, the nodes choose the fastest way that fits:

- The whole clip at once, if the card has room for it. Otherwise in pieces, and between them the clip's data can wait in RAM.
- Trunk layers that do not fit on the card wait in RAM. Those that do not fit there either are read from the SSD in every step.

This takes time, but with full attention the steps give the same result, bit for bit. Only the decoding can differ a little: on a small or full card, *Decode* makes the pictures in overlapping parts.

If the card still fills up, the finished steps are kept and the current one is repeated with less on the card.

The [report](reference/report.md) says what was chosen. To choose yourself, use `piece_tokens`, `waiting_tokens` and `trunk_from_ssd` in [Load Model](reference/settings.md#magi-2-home-load-model).

## A rented machine or a container

[From an empty machine to the open page](without-a-card.md): one command. `python3 installer.py --check` measures card, driver, RAM and drive in 30 seconds and installs nothing.

Check these before you download 134 GB or more:

- **SSD:** ask for a local NVMe SSD. If it reads 7 GB/s or more, take [4 bits](weights.md): add `--weights w4a8`.
- **RAM:** the limit of the container counts, not the RAM of the machine. The nodes stay below it.
- **Driver:** 580 or newer. You cannot change it from inside a container.
- **Processors:** if you may use fewer than the report shows under "Threads", set `OMP_NUM_THREADS` to that number before you start ComfyUI.

This tests card, driver and PyTorch in about two minutes, without the model files. In the ComfyUI folder:

```bash
python custom_nodes/ComfyUI-MAGI2-Mamad/tests/card_check.py
```

## Windows

This check shows in about 10 minutes, without the model files, whether the nodes run on your PC. In PowerShell, in the folder that holds `python_embeded` and `ComfyUI`:

```powershell
.\python_embeded\python.exe -s .\ComfyUI\custom_nodes\ComfyUI-MAGI2-Mamad\tests\windows_check.py
```

It writes `magi2_windows_check.txt`. If something fails, [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) and attach the file.
