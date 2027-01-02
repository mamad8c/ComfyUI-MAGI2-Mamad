# Every setting

The defaults work as they are. ComfyUI shows the same texts beside each node: select it and press *i*. Times are for 5 seconds at 896×512, unless noted. ᴬ marks settings that are folded away: *More settings* on the node shows them (in Nodes 2.0: *Show advanced inputs*). One that you changed stays visible.

**Find a node**

| For | Nodes |
|---|---|
| Model and memory | [Load Model](#magi-2-home-load-model) · [Load LoRA](#magi-2-home-load-lora) · [Choose Quality](#magi-2-home-choose-quality) · [Attention](#magi-2-home-attention) · [Shortcuts](#magi-2-home-shortcuts) · [Small Steps](#magi-2-home-small-steps) |
| Prompt | [Text Encode](#magi-2-home-text-encode) · [Prompt](#magi-2-home-prompt) · [Idea](#magi-2-home-idea) · [Text Encode (Several Prompts)](#magi-2-home-text-encode-several-prompts) · [Join Texts](#magi-2-home-join-texts) |
| Size and sampling | [Empty Latent](#magi-2-home-empty-latent) · [Sampler](#magi-2-home-sampler) · [Sampler (Advanced)](#magi-2-home-sampler-advanced) · [Variation](#magi-2-home-variation) · [Time Estimate](#magi-2-home-time-estimate) |
| People who speak, camera | [Talk](#magi-2-home-talk) · [Camera Move](#magi-2-home-camera-move) |
| References | [References](#magi-2-home-references) · [Reference](#magi-2-home-reference) · [Encode References](#magi-2-home-encode-references) |
| A finished clip | [Continue Clip](#magi-2-home-continue-clip) · [Change Seconds](#magi-2-home-change-seconds) · [Improve Clip](#magi-2-home-improve-clip) · [Change Shape](#magi-2-home-change-shape) · [Bridge](#magi-2-home-bridge) · [New Sound](#magi-2-home-new-sound) · [Mix Sound](#magi-2-home-mix-sound) · [Cut Clip](#magi-2-home-cut-clip) · [Encode Clip](#magi-2-home-encode-clip) · [Refiner](#magi-2-home-refiner) |
| Pictures first, scenes | [Choose Picture](#magi-2-home-choose-picture) · [Scenes](#magi-2-home-scenes) · [Save Scene](#magi-2-home-save-scene) |
| Decode, save, join, compare | [Decode](#magi-2-home-decode) · [Save Clip](#magi-2-home-save-clip) · [Join Clips](#magi-2-home-join-clips) · [Match Look](#magi-2-home-match-look) · [Compare Clips](#magi-2-home-compare-clips) · [Try Values](#magi-2-home-try-values) · [Save Latent](#magi-2-home-save-latent) · [Load Latent](#magi-2-home-load-latent) |
| Many clips, different settings | [Night List](#magi-2-home-night-list) · [Run Together](#magi-2-home-run-together) · [Generation](#magi-2-home-generation) · [Generation (Advanced)](#magi-2-home-generation-advanced) · [Generation (Custom)](#magi-2-home-generation-custom) |
| ComfyUI's samplers | [for KSampler](#magi-2-home-for-ksampler) · [Load LoRA (KSampler)](#magi-2-home-load-lora-ksampler) |
| Old workflows | [Sampler (old)](#magi-2-home-sampler-old) |

**Which setting changes what**

| I want | Setting | Price |
|---|---|---|
| more precise experts | `quality` at *best*, or `bits` | more GB read per step |
| faster steps | `ram_gb` higher | RAM |
| less read from a slow SSD | `experts` in *Load Model* | another clip, details may suffer |
| less RAM used | `max_ram_gb` in *Load Model* | slower steps with a slow SSD |
| the RAM and the card back after a clip | ComfyUI's *Unload Models*, or `keep_ram` off | the next clip starts later |
| less card memory used | `keep_free_gb` higher, smaller `width`, `height` or `seconds` | fewer experts or layers on the card |
| a longer or larger clip | nothing: [the nodes plan the memory](../your-pc.md#how-the-nodes-use-your-memory) | time |
| cheaper attention | [*Attention*](../workflows/attention.md) | small changes in the picture |
| a faster large clip | [*Small Steps*](../workflows/small-steps.md) | a little softer |
| a clip in fewer steps | *Load LoRA*, `steps` at [8](../workflows/lora-8-steps.md) or [6](../workflows/lora-6-steps.md) | quality: see the pages |
| a sharper preview, or none | [see here](../workflows/text-to-video.md#the-preview) | — |
| faster references | `image_scale` at 0.5: [times](../workflows/references.md#time); `video_scale` at 0.5 | detail |

## MAGI-2 Home Load Model

Chooses the MAGI-2 weights, and how much RAM and card memory they may use. The automatic values fit your card, RAM and SSD.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model` | auto | auto, installed files | The weights. auto: our file if you have it. Otherwise the smallest one from Alissonerdx, or one with 4 bits or more if the SSD reads 7 GB/s or more. Unfinished downloads are left out, and the log names the file. With other files than ours, leave `trunk` on auto; `quality`, `bits` and `min_bits` change nothing, because their bits are fixed. [Which weights?](../weights.md) |
| `ram_gb` | 0 | 0 to 10000 | GB of RAM for the experts, the 96% of the model of which every step reads only the parts it needs. They are kept for the next clip. 0: what is free, minus a tenth (at least 6 GB) and room for the pictures, up to what the clip can use: about 105 to 120 GB with the defaults, up to about 260 GB with `min_bits` 4. A number you enter is not limited, except by the free RAM. If ComfyUI closes while it loads, enter fewer GB here |
| `trunk` ᴬ | auto | auto | The 4% of the model outside the experts. auto: from the model file |
| `trunk_layers` ᴬ | -1 | -1 to 40 | How many of these 40 layers stay on the card; the others wait in RAM. -1: as many as fit. Fewer: room for larger clips, but slower steps |
| `card_gb` ᴬ | -1 | -1 to 10000, steps of 0.5 | GB of the card for experts. -1: what is left beside the layers and a margin. Too high: the clip can stop with an error |
| `ssd_gb_s` ᴬ | 0 | 0 to 100, steps of 0.1 | The SSD's speed, for planning. 0: measured once, in a few seconds, and remembered in `user/magi2_home/ssd.json`. The test also finds the fastest way to read your SSD. If a clip shows another speed, the next one measures again |
| `read_ahead` ᴬ | auto | auto, on, off | Reads the first step while the prompt is encoded. auto: only if the RAM is enough for both. on with too little RAM: slower |
| `retries` ᴬ | 3 | 0 to 100 | New tries if the card's memory runs out, each with 2.5 GB less for experts. Finished steps are kept, and the clip stays the same. If that isn't enough, the clip goes on in pieces, unless *Attention* is on |
| `unload_models` ᴬ | on | on, off | Moves ComfyUI's other models off the card before sampling. They load again later |
| `self_test` ᴬ | on | on, off | Tests the card's arithmetic before the first clip, and after a new driver, card, PyTorch or version of these nodes. Once |
| `keep_timings` ᴬ | on | on, off | Adds size, settings and times of each clip to `user/magi2_home/runs.jsonl`, for *Time Estimate*. No prompts, no file names. The file stays on your PC |
| `keep_free_gb` ᴬ | 1 | 0 to 10000, steps of 0.25 | GB of the card that stay free for the screen and other programs. If they take more during a clip, raise it |
| `piece_tokens` ᴬ | 0 | -1 to 10,000,000 | How many tokens of a clip the card computes at once. 0: the whole clip if it fits, otherwise pieces. -1: always the whole clip. Smaller pieces need less card memory and take longer; the clip stays the same. 5 s at 896×512 has about 30,000 tokens |
| `waiting_tokens` ᴬ | -1 | -1 to 10,000,000 | How many tokens wait in RAM meanwhile, 49 KB each. More frees more of the card and takes longer. -1: as many as needed. Only with `piece_tokens` above 0 |
| `trunk_from_ssd` ᴬ | auto | auto, off, more | auto: layers of the trunk that fit neither on the card nor in RAM are read from the SSD in every step. Slower; the clip stays the same. For QTIP Mix, 4-bit and EntroPack, this writes about 19 GB to ComfyUI's user folder once. off: they go into RAM, and if that is full, ComfyUI may close. more (Experimental): [with less RAM](../your-pc.md#less-than-32-gb-of-ram) |
| `keep_ram` ᴬ | on | on, off | Keeps the weights in RAM and on the card for the next clip, which then starts sooner. Off: other programs get both back after every clip. Both also go back with ComfyUI's *Unload Models*, and when other models need the room |
| `resume` ᴬ | on | on, off | After a cancel, a crash or a restart, the next *Run* with the same settings and seed goes on after the last finished step. The step is kept in `user/magi2_home/resume` until the clip is done, at most a week |
| `max_ram_gb` ᴬ | 0 | 0 to 10000 | GB of RAM that ComfyUI may use in all: weights, clip, finished pictures and ComfyUI itself. The nodes divide it by themselves. 0: all that is free. It is a plan, not a wall: other nodes can take more |
| `experts` ᴬ (`keep_experts`) | all | all, half, auto, 75%, 50% | Experimental. How many of the model's experts are used. With fewer, less is read from the SSD, but the clip comes out differently and details may suffer. For single shots. In stories with several shots, cuts can blur. Clips that go on from another one can get light dots with 50%: take 75% or more there. half: every step uses the half that it needs most. auto: the same, but the first two steps use all. 75%, 50%: those that other clips needed most. Not with EntroPack. [Fewer experts](../workflows/fewer-experts.md) |
| `experts_per_token` ᴬ (`top_k`) | 8 | 8, 7, 6 | Experimental. How many experts compute each part of the clip. 8: as the model was trained. With 7 or 6, the card has less to do in every step, but the clip changes and details can suffer. It helps where the card sets the pace, not the SSD: 145 instead of 154 s for 5 seconds at 896×512 with 6, on an RTX 5090 |
| `min_bits` ᴬ | auto | auto, 1, 2, 4 | The fewest bits an expert may get: 1, 2 or 4. auto: 2 in steps with a LoRA if the clip has fewer than 10, otherwise 1. If you type `bits` in the sampler, such as `1.58*8`, auto leaves them as they are. 2 or 4 also raises typed bits |

Only *MAGI-2 Home* samplers and *for KSampler* accept this `model`.

## MAGI-2 Home Load LoRA

Adds a LoRA made for MAGI-2, between *Load Model* and the sampler. Several in a row are combined.

For fewer steps than 16, see [8 steps](../workflows/lora-8-steps.md) and [6 steps](../workflows/lora-6-steps.md).

| Setting | Default | Range | What it does |
|---|---|---|---|
| `lora_name` | — | installed files | A file from `models/loras` or `models/magi2/loras`. It costs less than 0.5 s per step. If a LoRA names its own strengths, such as our [LoRA for the sound](../workflows/lora-8-steps.md#a-lora-for-the-sound), they are filled in when you choose it. What you typed stays |
| `strength_model` | 1 | -100 to 100 | How strongly it works. 0 switches it off, unless `sound_strength` is a number |
| `skip_layers` ᴬ | empty | text | Layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1,38,39` or `0-1,38-39`. `38:0.5` gives layer 38 half of the strength. `auto` leaves out the layers known to do harm: 0 and 1 in Alissonerdx's DMD2 v3 and v4, none in other files. The report names them |
| `first_step` ᴬ | 1 | 1 to 10000 | The LoRA works from this step on. The steps before it run without it and are as long as in a clip of 16 steps, unless a LoRA for few steps, such as v3 or Ludicrous, works there already. Only the scheduler *simple* changes the length of the steps |
| `last_step` ᴬ | 10000 | 1 to 10000 | The LoRA works up to this step. 10000: to the end |
| `sound_strength` ᴬ | same | same, or -100 to 100 | How strongly the LoRA changes the sound: voices, noises, music. same: as `strength_model`. Sound good, picture too harsh: lower `strength_model` and write the old number here. With `strength_model` 0, it works on the sound alone. The picture can still change a little, because the model makes both together. Experts always use `strength_model` |
| `start_percent` ᴬ | 0 | 0 to 1 | Where in the steps the LoRA begins, for any number of steps. 0: at the first. 0.75: at step 4 of 4, or 7 of 8. The steps keep their length |
| `end_percent` ᴬ | 1 | 0 to 1 | Where in the steps it ends. 1: after the last one |
| `sound_when` ᴬ | with the picture | with the picture, beside the picture, after the picture | When the LoRA changes the sound. For a LoRA of the sound, with `strength_model` 0. *beside the picture*: in the same steps, but only the sound changes, and the picture stays exactly as it is without the LoRA. Almost no extra time. *after the picture*: the same picture too, but after the last step, four more steps make the sound anew. 5 s at 896×512 took 30 s longer (RTX 5090). Experimental |
| `model` | — | wire | From *Load Model* or another *Load LoRA* |

## MAGI-2 Home Load LoRA (KSampler)

The same as [MAGI-2 Home Load LoRA](#magi-2-home-load-lora). This node is for the `MODEL` of *MAGI-2 Home for KSampler*. `sound_when` has no *after the picture* here, and *beside the picture* needs `cfg` 1 and the sampler *euler*, *dpmpp_2m*, *res_multistep* or *uni_pc*. With others, the LoRA works with the picture, and the report says so.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `lora_name` | — | installed files | A file from `models/loras` or `models/magi2/loras` |
| `strength_model` | 1 | -100 to 100 | How strongly it works. 0 switches it off, unless `sound_strength` is a number |
| `skip_layers` ᴬ | empty | text | Layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1`. `38:0.5`: half of the strength. `auto`: without the layers known to do harm |
| `first_step` ᴬ | 1 | 1 to 10000 | The LoRA works from this step on. ComfyUI's scheduler sets the length of the steps |
| `last_step` ᴬ | 10000 | 1 to 10000 | The LoRA works up to this step. 10000: to the end |
| `sound_strength` ᴬ | same | same, or -100 to 100 | How strongly the LoRA changes the sound. same: as `strength_model` |
| `start_percent` ᴬ | 0 | 0 to 1 | Where in the steps the LoRA begins, for any number of steps. 0: at the first. 0.75: at step 4 of 4, or 7 of 8. The steps keep their length |
| `end_percent` ᴬ | 1 | 0 to 1 | Where in the steps it ends. 1: after the last one |
| `model` | — | wire | From *for KSampler* or another node of this kind |

## MAGI-2 Home Choose Quality

Fast, Good or Best, with the time that your clip takes on this PC. Put it between *Load Model* and the sampler, and connect both `model` and `steps`.

| `quality` | Steps | LoRA | Size of the steps |
|---|---|---|---|
| Fast | 8 | yes | the first 6 at three quarters of the width and height |
| Good | 8 | yes | full |
| Best | 16 | no | full |

Fast is a little softer. It saves time with large clips and slower cards, and none if the PC mostly waits for the SSD: the node says so. If the LoRA is missing, press *Download* in *Load Model*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `quality` | Good | Fast, Good, Best | The choice. Size and length stay yours, in *Empty Latent* |
| `steps` ᴬ | 0 | 0 to 10,000 | 0 takes the number from the table |
| `small_steps` ᴬ | -1 | -1 to 10,000 | How many steps, from the first on, are smaller. -1: as in the table |
| `lora_name` ᴬ | magi2_dmd2_v3_4-6step_WIP_g0042.safetensors | a list | The LoRA for Fast and Good. Best uses none |
| `strength_model` ᴬ | 0.8 | -100 to 100 | How strongly it works |
| `skip_layers` ᴬ | 0,1 | text | Layers, 0 to 39, that the LoRA leaves unchanged |
| `first_step` ᴬ | 5 | 1 to 10,000 | The LoRA works from this step on. The steps before decide the scene without it |
| `model` | — | wire | From *Load Model*, *Load LoRA* or *Attention* |
| `vae` | — | wire | The Wan 2.2 VAE. Fast needs it to enlarge the clip after the smaller steps. Without it, all steps have the full size |

## MAGI-2 Home Text Encode

Write your prompt here. The text encoder Qwen3.5-27B turns it into what MAGI-2 reads: 5 to 35 s, 1 GB of card memory. An unchanged prompt is not encoded again, also after a restart.

Describe what happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_encoder` | — | installed files | Qwen3.5-27B, as one file or as the folder with its parts. [All forms](../weights.md#a-text-encoder-you-already-have) |
| `prompt` | — | text | What happens in the clip. `{a\|b}` picks one at random |
| `keep` ᴬ | on | on, off | Keeps the encoded prompt, and the encoded pictures, videos and sounds of the workflow, in `magi2_home` in ComfyUI's user folder, at most 1.3 GB in all: after a restart they are there at once. Your words are not stored, but a picture can be made again from its file, so pictures, videos and sounds go after 7 days unused. off: nothing of this workflow is kept |
| `negative` | empty | text | Experimental. What the picture should not show, such as `text, logo, subtitles`. [How it works](../workflows/negative.md) |
| `negative_strength` ᴬ | 2.5 | 0 to 20, steps of 0.1 | How strongly the picture is pushed away from `negative`. 0: off |
| `negative_from` ᴬ | 0.25 | 0 to 0.7, steps of 0.05 | The part of the steps before `negative` acts. 0: from the first step, which can change the whole scene |
| `references` | — | wire | The pictures, videos and sounds that the prompt calls `ref_1`, `ref_2` or `@Image1`, `@Video1`, `@Audio1` |
| `convert` ᴬ | auto | auto, off | auto: names such as `<image_1>`, `[Image 1]` or `@图片1` become those that MAGI-2 knows, and the JSON of Sand.ai's prompt helper becomes headings. off: as before 2.9.0 |
| `clip` | — | wire | A Qwen3.5-27B from ComfyUI's *Load CLIP*, instead of `text_encoder`. ComfyUI keeps up to 18 GB of it in RAM |

The prompt is placed inside the fixed Chinese text of Sand.ai's code. `text` also fits ComfyUI's own samplers. The encoded text of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) fits our samplers.

## MAGI-2 Home Prompt

Writes the prompt from single fields, in the order that suits MAGI-2. Empty fields are left out. *Examples* fills in one of twelve scenes for you to change. Connect `prompt` to *Text Encode*. [Write a prompt](../prompts.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `scene` | empty | text | The place, the light, and who is there: age, hair, clothes |
| `what_happens` | empty | text | One thing after the other. For several scenes, start each on a new line: `Shot 1. …` |
| `camera` | empty | text | "stays still", "follows her from behind" |
| `speech` | empty | text | One line per speaker: `The woman (whispering): They are hard to spot.` |
| `sounds` | empty | text | What one hears besides the voices |
| `music` | none | none, quiet, described in sounds | none writes "No music.", quiet "Quiet music in the background." |
| `style` | empty | text | "realistic", "hand-drawn cartoon" |
| `shot` | as written | a menu | How close the camera is, and from where it looks. *as written*, here and below: adds nothing |
| `camera_moves` | as written | a menu | Stays still, comes closer, follows, circles … |
| `light` | as written | a menu | Daylight, window, evening sun, neon … |
| `look` | as written | a menu | Natural, cinema, phone video, cartoon, clay figures … |
| `sound` | as written | a menu | What one hears in the background, or music. With music here, `music` no longer writes "No music." |
| `from_assistant` | empty | text | A finished prompt from an AI assistant, or the JSON of Sand.ai's prompt helper. Used instead of all other fields |
| `layout` ᴬ | sentences | sentences, headings | headings: the fields under the headings of Sand.ai's prompt helper |

## MAGI-2 Home Idea

Experimental. Writes a long, exact prompt from one sentence, on your PC. On a card with 24 GB or more, nothing has to be downloaded: Qwen3.5-27B, which reads the prompts of MAGI-2, writes it too.

Connect the output to `prompt` of *Text Encode*. Press *Write the prompt*, or Run for prompt and clip together.

The prompt appears in the node, and you can change it. Your text stays when you change a setting. A new idea or the button writes a new one. Empty the box and run it to get the written one back.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `idea` | empty | text | One sentence, in any language. What you name is kept: people, words they say, camera, music, several scenes |
| `seconds` | 5 | 0.1 to 3600, steps of 0.5 | The length of the clip, as in *Empty Latent*. In a film, the length of each scene |
| `scenes` | 1 | 1 to 100 | More than 1 writes a film of so many scenes, for `scenes` of *Scenes*. Each scene goes on where the last one ends, or begins a new shot with `cut: yes` |
| `seed` | 0 | 0 to 2⁶⁴ − 1 | Another number gives another prompt. The same idea, seed and settings give the same one, and the clip isn't made again |
| `prompt` | empty | text | What you change here stays when you change a setting. A new idea or the button below writes a new one. An empty box gets the written prompt back |
| `picture_is` | first picture | first picture, ref_1, only for the idea | `first picture`: the clip begins with it. `ref_1`: a reference. `only for the idea`: MAGI-2 doesn't get it, so the prompt describes it. Connect the picture to MAGI-2 too, except for the last |
| `writer` ᴬ | auto | auto, Ollama or LM Studio | auto takes Qwen3.5-27B on a card with 24 GB or more. On a smaller card, it takes the largest Qwen3.5 or Gemma 4 in `models/text_encoders` that fits. If there is none, press *Download* in the node: Qwen3.5-9B, 7.3 GB |
| `temperature` ᴬ | 0.7 | 0 to 2, steps of 0.05 | Lower stays closer to your sentence, higher adds more of its own |
| `max_tokens` ᴬ | 2048 | 64 to 32,768 | The longest prompt that it may write. A film gets at least 512 for each scene |
| `address` ᴬ | empty | text | For Ollama or LM Studio. Empty: this PC, with the usual port. Or another PC in your network: its address, a colon and the port (11434 for Ollama, 1234 for LM Studio) |
| `model_name` ᴬ | empty | text | For Ollama or LM Studio, such as qwen3.5:9b. Empty: the model listed at the top there |
| `picture` | — | wire | The writer looks at it |

## MAGI-2 Home Text Encode (Several Prompts)

Several prompts, one clip for each. The clips are computed together and share the reading from the SSD.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_encoder` | — | installed files | The Qwen3.5-27B file |
| `prompts` | — | 2 to 32 | How many boxes there are |
| `prompt_1`, `prompt_2` … | — | text | What happens in clip 1, clip 2 and so on. A text from another node can be connected |
| `references` | — | wire | The same for all clips, see *Reference* |
| `convert` ᴬ | auto | auto, off | See *Text Encode* |

For one prompt with several seeds, use *Text Encode* and set `batch_size` in *Empty Latent*.

## MAGI-2 Home Join Texts

Joins the prompts of several *Text Encode* nodes, so that one sampler computes their clips together.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_1`, `text_2` … | — | wire | One encoded prompt each. A new slot appears when the last one is connected, up to 100 |

## MAGI-2 Home References

Experimental. What the clip should follow: people, objects, places, styles, movements, voices. One picture, video or sound per slot. In the prompt, use the names of the inputs, and say what to keep. Connect the output to *Text Encode* and to *Encode References*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `ref_1`, `ref_2` … | — | wire | A picture, a video or a sound. A new input appears when the last one is connected, up to 100 |
| `take` | as written | as written, choose | *choose*: a menu for each of the first nine references: camera, cuts and movement; camera and cuts; movement; person; clothes; thing; place; look; voice. Each choice puts a line in front of every prompt |
| `video_sound` ᴬ | on | on, off | Also uses the sound inside the videos |
| `too_long` ᴬ | whole | whole, cut | For a video or sound of more than 30 s. whole: all of it is used. cut: only its first 30 s |
| `several_pictures` ᴬ | one video | one video, one reference each | When one input brings several pictures. one video: they are its frames. one reference each: the names after them move on, and the report shows the new ones |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | Frames per second of a video that comes as pictures |
| `detail` | all | all, leave out what looks alike | *leave out what looks alike*: smooth areas, black borders and what a video repeats are not computed, so steps are shorter. For the pictures and videos of this node |
| `leave_out` ᴬ | 0.5 | 0 to 0.95, steps of 0.05 | The most that `detail` leaves out, as a share of each picture and video. The larger number counts, here or in *Encode References* |
| `references` | — | wire | More references, from *Reference* or another pack. They count on after the ones here |
| `files` ᴬ | empty | text | More pictures, videos and sounds by their path, one per line. They count on after the connected inputs. A name alone is looked for in ComfyUI's folder `input`. *Save Clip*, *Save Latent* and *Scenes* leave full paths out of the workflow in the clip; other save nodes write them into it |

## MAGI-2 Home Reference

One reference per node. For most clips, [*References*](#magi-2-home-references) is simpler; this one can give a video another sound. Experimental.

One node behind the other gives `ref_1`, `ref_2` and so on. Connect the last one to *Text Encode* and to *Encode References*, use the names in the prompt, and say what to keep from each picture.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `references` | — | wire | The references before this one |
| `image` | — | wire | A picture; each one of a batch is its own reference. At full size it adds about a seventh of a 5 s clip at 896×512 |
| `video` | — | wire | A video, best from 2 to 30 s long. At full size, 5 s count as much as the clip itself: `video_scale` in *Encode References* makes it less |
| `audio` | — | wire | A sound, best from 2 to 30 s long. Beside a video, it replaces the video's own |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | Frames per second of a video that comes as single frames |
| `video_sound` ᴬ | on | on, off | Also uses the sound inside the video |
| `too_long` ᴬ | stop | stop, cut | For a video or sound of more than 30 s. stop: it is used whole, and a notice says so. cut: only its first 30 s are used |

The reference nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit our nodes too.

## MAGI-2 Home Encode References

Prepares the references for the sampler. Connect `ref_latents` to one of our samplers or to *for KSampler*, and the same references to *Text Encode*. What was encoded before is not encoded again, also after a restart: `keep` in *Text Encode* switches that off. Experimental.

For reference videos, set `video_scale` to 0.5, as in the workflow: a quarter of the computing.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `video_scale` | 1 | 0.01 to 100, steps of 0.05 | The size of reference videos. 1: at most 896×512 pixels in area. 0.5: a quarter of the area, so faster steps and less detail |
| `image_scale` | 1 | 0.01 to 100, steps of 0.05 | The size of reference pictures. 1: about 1 megapixel. 0.5: a quarter of the area, so faster steps and less detail |
| `longest_side` ᴬ | 0 | 0 to 16384, steps of 16 | The most pixels on the long side. 0: no limit |
| `video_fps` ᴬ | 12.5 | 0.01 to 1000, steps of 0.5 | Frames taken from each second of a video. MAGI-2 was made for 12.5; other values work only with our samplers. Fewer: faster, but quick movements get lost |
| `image_fit` ᴬ | pad | pad, crop, stretch | How a picture gets one of the model's 14 shapes. pad: black around it, as in Sand.ai's code. crop: cuts off what is too much. stretch: distorts it |
| `loudest` ᴬ | -31 | -200 to 0 | Louder reference sounds are turned down to this mean, in dB. 0: never. -31 is Sand.ai's value |
| `detail` | all | all, leave out what looks alike | *leave out what looks alike*: smooth areas, black borders and what a video repeats are not computed, so steps are shorter. The clip and all sounds keep every token |
| `leave_out` ᴬ | 0.5 | 0 to 0.95, steps of 0.05 | The most that `detail` leaves out, as a share of each picture and video. Where less looks alike, less goes |
| `pictures_after` ᴬ | 0.1 | 0 to 1, steps of 0.05 | The part of the steps before the model sees the reference pictures. 0.1: it sees them in every step of 8 but the first, so that the clip doesn't begin with one of them for a moment. 0: from the first step on, as in workflows from before 2.9.1 |
| `references`, `vae` | — | wire | From *References*, or from the last *Reference*; the Wan 2.2 VAE |

## MAGI-2 Home Empty Latent

Size, length and number of clips. It fits our samplers and ComfyUI's own, and can take a first picture, a last picture and a sound of your own.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `shape` | 16:9 | 16:9, 9:16 (phone), 1:1, 7:5, 4:3, 3:4, 21:9, as first_frame, custom | Fills in `width` and `height`. *as first_frame*: the shape of the picture connected there |
| `size` | medium | small, medium, 720p, 1080p, custom | Fills in `width` and `height`. Larger shows more detail and takes longer |
| `width`, `height` | 896, 512 | 16 to 16384, steps of 16 | The size in numbers. *Time Estimate* shows what a size costs |
| `seconds` | 5 | 0 to 3600, steps of 0.1 | The length, rounded up to the next one possible. 0: one still picture, without sound. Over 30, clips show coloured stains: longer films are made with [Scenes](../workflows/scenes.md) |
| `frames` ᴬ | 0 | 0 to 100,000 | Exactly this many frames instead of `seconds`. 0: `seconds` counts. 1: one still picture. *Decode* cuts to this number, ComfyUI's *VAE Decode* does not. With `first_frame` and `last_frame`, the clip can end up to three frames before the last one |
| `fps` | 12.5 | 0.01 to 1000 | Frames per second. The model was made for 12.5 and 25. More take longer |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several clips: one prompt with `seed`, `seed` + 1 and so on, or one prompt per clip. With `cfg` 1 and the samplers euler, uni_pc, res_multistep or dpmpp_2m they share the reading from the SSD; with others they are computed one after the other. Each further clip takes 2.84 GB of the card's memory at 896×512. What doesn't fit runs in the next round. All clips get the same picture and sound |
| `first_frame` | — | wire | The clip starts with this picture. The contrast can come out harder than from text alone, and in a crowd, a similar person can appear twice |
| `last_frame` | — | wire | The clip ends just before this picture, so another clip can start from it. Experimental: the model was not made for it. It works better together with `first_frame` |
| `frame_fit` ᴬ | crop | crop, pad, stretch | A picture of another shape: crop, pad or stretch |
| `guide_audio` | — | wire | This is the clip's sound, and the model makes a video with it. If it is shorter than the clip, the model goes on from there. For a voice to imitate, use *Reference* |
| `vae` | — | wire | The Wan 2.2 VAE, needed for the pictures |

Clips that are computed together are as good as alone, but not the same: they share the choice of the experts that get more bits. Clips that don't fit on the card together are computed one after the other and are the same as alone.

To change an earlier clip, connect its latent to the sampler and lower `denoise`.

## MAGI-2 Home Continue Clip

Continues a clip with its movement, light and voice. Takes the place of *Empty Latent*. *Decode* gives the old and the new part as one clip. [Continue a clip](../workflows/continue.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `video` | — | wire | The clip to continue: from *Load Video*, or the frames from *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `seconds` | 5 | 0.1 to 3600, steps of 0.1 | How much to add |
| `seen_seconds` ᴬ | 1 | 0 to 3600, steps of 0.1 | How many seconds of the clip the model sees at full size beside the new part. 1: movement goes on at the same speed. 0: only the last picture; with `where` at *before*, its first 8 frames. More takes longer |
| `width`, `height` ᴬ | 0, 0 | 0 to 16384, steps of 16 | 0: as the clip, at most 1280×720 in area. The old part gets this size too |
| `model_fps` ᴬ | 0 | 0 to 1000 | Frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the clip's own. The finished clip keeps its own |
| `frame_fit` ᴬ | crop | crop, pad, stretch | If the new size has another shape |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several continuations to choose from |
| `match_colors` ᴬ | on | on, off | Gives the new part the brightness, contrast and colors of the old one, so that nothing jumps where they meet |
| `memory_seconds` ᴬ | 5 | 0 to 3600, steps of 0.5 | How many more seconds of the clip the model hears, so that a voice changes less. `memory_scale` says whether it also sees them. 0: none. More takes longer |
| `memory_scale` ᴬ | 0.5 | 0.05 to 1, steps of 0.05 | How large it sees those seconds. 0.05: it only hears them. 0.5: half the width and height, for people or things that come back after a while |
| `audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |
| `fps` ᴬ | 12.5 | 1 to 240 | Only for a clip that comes as frames |
| `memory_noise` ᴬ | 0 | 0 to 1, steps of 0.01 | A little noise on the smaller pictures of `memory_seconds`, and on a single given picture. 0: none |
| `memory_until` ᴬ | 0.5 | 0 to 1, steps of 0.05 | The part of the steps in which the model sees the clip at the smaller size. 0.5: the first half, which decides movement and light. In all steps (1) it copies texture from the small pictures, and patterns appear |
| `match_detail` ᴬ | 1 | 0 to 1, steps of 0.05 | Keeps the fine detail of the new part as strong as in the old one, so that no pattern appears where they meet. 0: off |
| `where` | after | after, before | after: what happens next. before: what happened until then. The new part then comes in front and ends in the clip's first picture |

## MAGI-2 Home Change Seconds

Experimental. Makes a few seconds of a finished clip again. Everything before and after them stays as it is, picture and sound. Takes the place of *Empty Latent*. *Decode* gives the whole clip with the new part in it.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `from` | 2 | 0 to 36,000, steps of 0.1 | The seconds between which the clip changes. `to` at 0: up to the end. The model makes four frames at a time, so the new part can end up to three frames later; the report says when |
| `to` | 3.5 | 0 to 36,000, steps of 0.1 | The seconds between which the clip changes. `to` at 0: up to the end. The model makes four frames at a time, so the new part can end up to three frames later; the report says when |
| `change` | picture and sound | picture and sound, picture, sound | What is made again: both, the picture, or the sound. The other one stays |
| `seen_seconds` ᴬ | 3 | 0 to 3600, steps of 0.5 | How much of the clip the model sees before and after the new part. More takes longer |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | The size at which the new part is made. 0: as the clip, at most 1280×720 in area. The finished clip keeps its own |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | The size at which the new part is made. 0: as the clip, at most 1280×720 in area. The finished clip keeps its own |
| `model_fps` ᴬ | 0 | 0 to 1000, steps of 0.5 | Frames per second that the model makes. 0: as the clip, at most 32. The nearest that divides the clip's own is taken, and the finished clip keeps its own |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several versions to choose from |
| `match_colors` ᴬ | on | on, off | Gives the new part the brightness, contrast and colors of the clip around it |
| `fps` ᴬ | 12.5 | 1 to 240 | Only for a clip that comes as frames |
| `video` | — | wire | The clip: from *Load Video*, or the frames from *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |

## MAGI-2 Home Improve Clip

Experimental. Gives a finished clip cleaner detail, also one from another model, and enlarges it if you like. Or changes only a painted area. Connect `latent` to *Sampler*, and describe the clip in the prompt as it should be.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `strength` | 0.35 | 0.01 to 1, steps of 0.05 | How much is made again. Less stays closer to the clip, more repairs more. For something new in an area: 0.7 to 0.9 |
| `size` | as it is | as it is, 896 x 512, 1280 x 720, 1920 x 1088 | A larger size gives more detail and takes longer. Other shapes than 16:9 keep theirs and get the same number of pixels |
| `sound` | keep | keep, new | keep gives the clip's own sound back unchanged; a silent clip stays silent. new makes one from the prompt |
| `soft_edge` ᴬ | 32 | 0 to 1024, steps of 2 | Pixels around the area in which new and old blend |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | Your own size instead of `size` |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | Your own size instead of `size` |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several versions to choose from |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | For a clip that comes as frames |
| `video` | — | wire | The clip, from *Load Video* or *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `area` | — | wire | Only this area is made again, everything else stays as it is. One mask for the whole clip, or one for each frame |
| `audio` | — | wire | For a clip that comes as frames |

## MAGI-2 Home Change Shape

Experimental. Gives a finished clip another shape, such as 9:16 for phones: MAGI-2 paints what is missing around it. Connect `latent` to *Sampler*, and describe the whole picture in the prompt, also what is outside the clip.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `shape` | 9:16 | 9:16, 4:5, 3:4, 1:1, 4:3, 16:9, 21:9 | Width to height of the new clip |
| `size` | as the clip | as the clip, the clip keeps its size, 896 x 512, 1280 x 720, 1920 x 1088 | as the clip: as many pixels as now, so the clip gets smaller in the picture. the clip keeps its size: the picture grows around it, which takes longer |
| `zoom` | 1 | 1 to 100, steps of 0.05 | 1: the whole clip can be seen. Higher: it is larger, its sides are cut off, and less is painted |
| `place` | middle | middle, left, right, top, bottom | Where the clip lies in the new picture |
| `strength` ᴬ | 1 | 0.01 to 1, steps of 0.05 | 1: the new part is painted from the prompt and the clip alone. Lower: the clip's blurred edges show through in it |
| `sound` ᴬ | keep | keep, new | keep gives the clip's own sound back unchanged; a silent clip stays silent. new makes one from the prompt |
| `soft_edge` ᴬ | 32 | 0 to 1024, steps of 2 | Pixels inside the clip's edge in which old and new blend |
| `move_x` ᴬ | 0 | −16,384 to 16,384 | Pixels by which the clip moves from its place, to the right |
| `move_y` ᴬ | 0 | −16,384 to 16,384 | Pixels by which the clip moves from its place, down |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | Your own size instead of `size`. With width and height, `shape` has no effect |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | Your own size instead of `size` |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several versions to choose from |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | For a clip that comes as frames |
| `video` | — | wire | The clip, from *Load Video* or *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `follow` | — | wire | With a `zoom` above 1: what stays in the picture where the sides are cut off. One mask for the whole clip, or one for each frame |
| `audio` | — | wire | For a clip that comes as frames |

## MAGI-2 Home Bridge

Experimental. Makes the seconds between two clips, with the movement, light and sound of both. Without `next_video`, the clip becomes a loop. Takes the place of *Empty Latent*; *Decode* gives the finished clip.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `seconds` | 3 | 0.1 to 3600, steps of 0.1 | How long the new part is |
| `result` | both clips and the new part | both clips and the new part, only the new part | Both clips and the new part, or only the new part. A loop is the clip and the new part |
| `next_seconds` ᴬ | 1 | 0.1 to 3600, steps of 0.1 | How much of the next clip's start the model sees, picture and sound: so the new part ends in its movement |
| `memory_seconds` ᴬ | 5 | 0 to 3600, steps of 0.5 | How much of the first clip's end the model sees at a smaller size, picture and sound |
| `memory_scale` ᴬ | 0.5 | 0.05 to 1, steps of 0.05 | The size at which it sees that. 0.5: half the width and height |
| `memory_noise` ᴬ | 0 | 0 to 1 | A little noise on the smaller pictures of `memory_seconds`, and on a single given picture. 0: none |
| `match_colors` ᴬ | on | on, off | The new part begins with the brightness, contrast and colors of the first clip and ends with those of the next |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the first clip, at most 1280×720 in area. Both clips get this size |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the first clip, at most 1280×720 in area. Both clips get this size |
| `frame_fit` ᴬ | crop | crop, pad, stretch | For a clip of another shape. crop: fills the picture. pad: black bars. stretch: distorts it |
| `model_fps` ᴬ | 0 | 0 to 1000, steps of 0.5 | Frames per second that the model makes. 0: 12.5 or 25, whichever is nearer to the first clip's own. The finished clip keeps the first clip's own |
| `fps` ᴬ | 12.5 | 1 to 240 | For clips that come as frames |
| `next_fps` ᴬ | 12.5 | 1 to 240 | For clips that come as frames |
| `batch_size` ᴬ | 1 | 1 to 4096 | Several new parts to choose from |
| `video` | — | wire | The clip before, from *Load Video*, or the frames from *Decode* |
| `vae` | — | wire | The Wan 2.2 VAE |
| `next_video` | — | wire | The clip after. Empty: the new part leads back to the start of the first clip, a loop |
| `audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |
| `next_audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |

## MAGI-2 Home New Sound

Makes new speech and noises for a finished video. The model sees a small copy of the pictures. With strength below 1 it begins from the old sound. Connect `audio` to *Create Video*, with the video's own pictures and frame rate, or to *Preview Audio*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `seed` | 42 | 0 to 2⁶⁴ − 1 | Another number gives another sound |
| `steps` | 16 | 1 to 10,000 | More take longer |
| `fps` | 12.5 | 0.01 to 1000 | Only for a video that comes as frames. Connect `fps` of *Decode* |
| `longest_side` ᴬ | 448 | 16 to 16,384, steps of 16 | The longer side, in pixels, of the pictures that the model sees. Lower needs less memory |
| `model_fps` ᴬ | 12.5 | 12.5, 25 | Frames per second that it sees. 25: for fast action, takes longer |
| `quality` ᴬ | balanced | fast, balanced, best, full | As in *Sampler* |
| `strength` | 1 | 0.05 to 1 | How much of the sound is made again. 1: everything, without the old sound. To keep the words and their timing, try 0.6. All `steps` are made, whatever it says |
| `model` | — | wire | From *Load Model*, also through *Load LoRA* |
| `positive` | — | wire | From *Text Encode*: what one sees and hears, spoken words in quotation marks. Several prompts give one track each |
| `vae` | — | wire | `wan2.2_vae.safetensors`, for reading the pictures |
| `video` | — | wire | From *Load Video*, or `images` from *Decode* |
| `ref_latents` | — | wire | From *Encode References*, for a voice of your choice |
| `old_sound` | — | wire | For `strength` below 1: the sound to begin from. `samples` of the sampler, or an audio. Not needed if the video has its sound inside |

## MAGI-2 Home Mix Sound

Puts music, noises or a voice under a finished clip. Connect *Save Video*. Example: `magi2_home_mix_sound.json`. [How to use it](../workflows/mix-sound.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `added_is` | music | music, noises, voice | music and noises lie under the clip's voices. voice: the added voice is in front, and the clip gets quieter under it |
| `volume_db` | 0 | -60 to 60, steps of 0.5 | Volume of the added sound. 0: automatic. Higher is louder |
| `lower_under_voice` | 10 | 0 to 60, steps of 0.5 | By how many dB the sound under a voice goes down while somebody speaks. 0: not at all |
| `start` ᴬ | 0 | 0 to 86,400, steps of 0.1 | Second of the clip at which the added sound begins |
| `if_shorter` ᴬ | repeat | repeat, once | If music or noises are shorter than the clip. repeat: they go on without a gap. once: they end softly. A voice is never repeated |
| `fade_in`, `fade_out` ᴬ | 0.3, 1.5 | 0 to 60, steps of 0.1 | Seconds in which music comes in, and goes out at the end |
| `keep_from_clip` ᴬ | all | all, only the speech, nothing | What stays of the clip's own sound. *only the speech*: its noises fade out in the pauses, and whispering can go with them |
| `loudness` ᴬ | -14 | -60 to 0, steps of 0.5 | Loudness of the whole in LUFS. -14: as on YouTube and most websites. 0: the clip keeps its own |
| `video` | — | wire | The finished clip, or only its sound: `audio` from *Decode* |
| `add` | — | wire | The sound to add. Any length and sample rate, mono or stereo |

The outputs: `video` is the clip with its new sound, if a video is connected. `audio` is the sound alone, in stereo at 44.1 kHz.

## MAGI-2 Home Scenes

Makes a film scene by scene. Every Run makes the next scene, which goes on where the last one ends. [Several scenes](../workflows/scenes.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `scenes` | — | text | One box for each scene. *As one text*: all in one box, with a line `---` between two. [Settings for one scene](../workflows/scenes.md#for-one-scene) |
| `name` | scenes | text | The folder in `output/magi2_scenes`. Another name begins a new film |
| `run` | next scene | next scene, scene again, all scenes, still again | *next scene*: the first one that is missing or outdated. *scene again*: one scene once more, with another seed; the next Runs then make the ones after it again too. Then `run` goes back to *next scene*. *all scenes*: all that are missing, without stopping. *still again*: more stills of one scene |
| `scene` | 0 | 0 to 10000 | Which one *scene again* or *still again* makes. 0: the last one, or the stills of all scenes |
| `width`, `height` | 896, 512 | 16 to 16384, steps of 16 | The size of all scenes |
| `seconds` | 5 | 0.1 to 3600, steps of 0.1 | The length of a scene that has none of its own |
| `vae` | — | wire | The Wan 2.2 VAE |
| `every_scene` | — | text | Stands before the prompt of every scene |
| `people` | — | text | Who and what comes back, one line each: `woman: about sixty, short grey hair`. Each scene gets only the lines of those that it names. Two names for one: `woman, nurse: about sixty`. For a picture from *References*: `ref_1 named [woman]: her face and hair` |
| `first_frame` | — | wire | The first scene starts with this picture |
| `guide_audio` | — | wire | Experimental. The sound of the whole clip: every scene gets its part, unchanged. After its end, the model makes the sound |
| `together` | 0 | 0 to 3600 | How many seconds of the film one Run makes. 0: one scene. 10: as many scenes as fit into 10 s, if your PC has room for that; the others come with the next Run. There is no join between them, and the weights are read only once for all. Another number is used as you type it. *scene again* makes all of them again. Finished scenes stay as they are |
| `stills_first` | off | on, off | Experimental. The first Run makes still pictures of every scene, to choose from. Every scene then begins with its still: [Storyboard](../workflows/storyboard.md) |
| `stills_each` ᴬ | 2 | 1 to 100 | How many stills of each scene. *still again* makes at least 4 for one scene |
| `still_words` ᴬ | One still picture: how this scene begins. | text | Stands before the text of each still |
| `first_seed` ᴬ | 42 | 0 to 2⁶⁴ − 1 | The second scene gets the next one, and so on |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | Frames per second |
| `memory_seconds`, `memory_scale`, `seen_seconds`, `memory_noise`, `memory_until`, `match_detail` ᴬ | 5, 0.05, 1, 0, 0.5, 1 | | As in [*Continue Clip*](#magi-2-home-continue-clip) |

## MAGI-2 Home Talk

Experimental. The person in your picture speaks your recording, or your words. Connect *Scenes*. Example: `magi2_home_talk.json`. [How to use it](../workflows/talk.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `picture` | — | wire | The person, seen from the front. The clip takes the shape of this picture |
| `words` | — | text | With a recording: what is said in it. Without one: what the person should say. A line `---` begins the next scene |
| `manner` | natural | natural, calm, friendly, excited, serious, sad, angry, whispering | Face, gestures and, without a recording to play, the voice |
| `size` | 896 x 512 | 640 x 368, 896 x 512, 1280 x 720 | About how large the clip gets, in the shape of your picture |
| `audio` | — | wire | A recording of one person who speaks, without music. Not connected: the model speaks your words with a voice of its own |
| `recording` | play the recording | play the recording, only use its voice | The clip has this sound, unchanged; or the voice says the words you typed |
| `person` ᴬ | The person in the first picture | text | Who speaks, if there are several people in the picture |
| `more` ᴬ | — | text | What else happens, in every scene |
| `longest_scene` ᴬ | 15 | 1 to 3600 | A longer recording is cut at its pauses into scenes of at most this many seconds. Without a pause, a scene gets longer |
| `words_per_second` ᴬ | 0 | 0 to 20, steps of 0.1 | Without a recording to play: how fast the person speaks. 0: 1.8 to 2.9, by `manner` |

The outputs `scenes`, `guide_audio`, `width` and `height` go to *Scenes*, `references` to *Text Encode* and `ref_latents` to the sampler.

## MAGI-2 Home Save Scene

Saves the scene in `output/magi2_scenes` and shows the film so far. `scene` comes from *Scenes*, `images` and `audio` from *Decode*. `samples` from the sampler keeps the latents of every take.

## MAGI-2 Home Choose Picture

Shows several pictures and passes on the one you click. The nodes behind it wait until then. [Still pictures](../workflows/still-pictures.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `number` | 0 | 0 to 100,000 | The picture that goes on. A click sets it. 0: wait |
| `images` | — | wire | All pictures to choose from |

## MAGI-2 Home Time Estimate

Shows how long a clip will take on your PC, before you press Run.

Press *Measure this PC* once: it takes about 10 s, the first time longer. Before that, the estimate is a rough guess.

Put the node in front of the sampler: model, prompt and latent go through it unchanged. Without wires, it finds the sampler in the workflow by itself.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model`, `positive`, `latent_image` | — | wire | It reads the settings from them |
| the values in the node | — | — | They show what another size, length, number of clips, bits, RAM, SSD or card would change. The workflow stays as it is until you press *Set in the workflow* |

It also gives the estimate as `text` and as `seconds_per_clip`.

## MAGI-2 Home Sampler

Makes the clip, picture and sound together. It works like ComfyUI's *KSampler*, without `cfg` and without a negative prompt, which MAGI-2 doesn't use.

`report` says for every step the bits, the GB read and the time, and lists what was chosen automatically.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `seed` | 42 | 0 to 2⁶⁴ − 1 | The clip. The same seed gives the same clip only with the same version on the same kind of card |
| `steps` | 16 | 1 to 10000 | The model is made for 16. Fewer only with a LoRA made for it. Each step takes the same time |
| `sampler_name` ᴬ | euler | ComfyUI's list | euler is the model's own. uni_pc, res_multistep and dpmpp_2m also use the steps before, in the same time. heun and others compute the model twice per step |
| `scheduler` ᴬ | simple | ComfyUI's list | How the noise falls. simple is the model's own |
| `denoise` ᴬ | 1 | 0 to 1 | 1 makes a new clip. Lower keeps more of the clip in `latent_image`. The number of steps stays the same |
| `quality` | balanced | fast, balanced, best, full | Average bits per expert weight. *fast* 1.4, *balanced* 1.58, *best* 2.25. The first of 16 steps takes 1. *best* reads 40% more. *full*: 4 in every step, reads 2.5 times as much, for an SSD with 7 GB/s or more |
| `model` | — | wire | From *Load Model* or *Load LoRA* |
| `positive` | — | wire | The encoded prompt; for several clips, all prompts |
| `latent_image` | — | wire | From *Empty Latent*, or a clip to change |
| `ref_latents` | — | wire | From *Encode References* |

After every step, the node plays the clip as a small, soft picture. It is sharper with [a small decoder](../workflows/text-to-video.md#the-preview). ComfyUI's setting *Live preview method* switches it off.

Each expert gets 1, 2 or 4 bits, by what it added to the clip one step earlier. Up to 64 reads run at once.

`latent` goes to *Decode* and to ComfyUI's nodes, `samples` to the decoders of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper.

## MAGI-2 Home Sampler (Advanced)

*MAGI-2 Home Sampler* with every setting: those of ComfyUI's *KSampler (Advanced)* and MAGI-2's own. The rest is explained under [MAGI-2 Home Sampler](#magi-2-home-sampler).

| Setting | Default | Range | What it does |
|---|---|---|---|
| `add_noise` ᴬ | enable | enable, disable | disable: `latent_image` already holds noise, from a sampler that stopped earlier |
| `noise_seed` | 42 | 0 to 2⁶⁴ − 1 | Like `seed` |
| `cfg` | 1 | 0 to 100, steps of 0.1 | MAGI-2 was made for 1, without a negative prompt. Any other value: twice the time |
| `start_at_step`, `end_at_step` ᴬ | 0, 10000 | 0 to 10000 | How many steps to skip at the beginning, and the step after which it stops |
| `return_with_leftover_noise` ᴬ | disable | disable, enable | enable: leaves the noise in, for the next sampler |
| `bits` | auto | text | auto: as `quality` says. A number from 1 to 4: all steps after the first. A plan for each step, such as `1*1+2.25*15`. `rise`: more bits where the SSD is fast enough; the same seed then gives another clip on another PC |
| `video_shift`, `audio_shift` ᴬ | 7, 3 | 0.01 to 1000, steps of 0.1 | higher: more steps at high noise, for picture and sound |
| `negative` | — | wire | What you don't want in the clip, used only if `cfg` is not 1 |
| `noise` | — | wire | Your own noise, instead of `noise_seed` |
| `sampler` | — | wire | Your own sampler, instead of `sampler_name` |
| `sigmas` | — | wire | Your own noise levels, from 1 to 0, instead of `steps` and `scheduler` |

The sound has its own noise level and is as far as the picture in every step.

## MAGI-2 Home Camera Move

The camera makes the move that you choose, through a picture or a finished clip. Experimental. Example: `magi2_home_camera_move.json`. [How to use it](../workflows/camera-move.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `picture` | — | wire | The first moment of the clip. Or a finished clip from *Load Video*, which then gets another camera |
| `vae` | — | wire | The Wan 2.2 VAE. The output `latent` needs it |
| `depth` | — | wire | A depth picture from any depth node. Without it, the depth is guessed |
| `move` | push in | push in, pull back, pan left, pan right, tilt up, tilt down, slide left, slide right, crane up, crane down, orbit left, orbit right, handheld, still | How the camera moves |
| `distance` | 1 | 0.1 to 3 | How far. For pan and orbit, 1 is a turn of 20 degrees |
| `seconds` | 5 | 0.1 to 3600 | The length of the clip. A finished clip that is longer ends there |
| `easing` | soft start and end | soft start and end, steady, soft start, soft end | How the speed changes |
| `prompt` | — | text | What happens. The words for the camera are put in |
| `move_seconds` ᴬ | 0 | 0 to 3600 | How long the move takes. 0: until the end |
| `wait_seconds` ᴬ | 0 | 0 to 3600 | For how long the camera stays still before it moves |
| `handheld` ᴬ | 0 | 0 to 3 | Adds the small movements of a hand |
| `handheld_seed` ᴬ | 0 | 0 to 2⁶⁴ − 1 | Another number gives other small movements |
| `strength` ᴬ | 0.85 | 0.01 to 1 | How much is made new. 0.8: follows the camera more exactly. 0.9: more life, less camera. For a finished clip: 0.75 |
| `sound` ᴬ | keep | keep, new | For a finished clip. keep: its own sound. new: made from the prompt |
| `picture_is` ᴬ | at the start | at the start, at the end | When the clip shows your picture as it is |
| `parallax` ᴬ | 1 | 0 to 2 | How much more near things move than far ones |
| `depth_colors` ᴬ | white is near | white is near, black is near | white is near: bright parts of the depth picture are close to the camera |
| `camera_words` ᴬ | on | on, off | Puts the words for the camera into the prompt |
| `width`, `height` ᴬ | 0 | 0 to 16384 | The size of the clip. 0: the shape of your picture, with at most as many pixels as 896×512. A finished clip keeps its size |
| `fps` ᴬ | 12.5 | 0.01 to 1000 | Frames per second of the clip |

## MAGI-2 Home Variation

More clips like the one you like. Connect it to `noise` of *Sampler (Advanced)* and leave prompt, size, length and steps as they were. Example: `magi2_home_variations.json`. [How to use it](../workflows/variations.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `clip_seed` | 42 | 0 to 2⁶⁴ − 1 | The seed of the clip you like. The sampler's own seed is then not used |
| `variation` | 0.2 | 0 to 1 | How different the new clip is. 0: the same clip. 1: another clip |
| `variation_seed` | 1 | 0 to 2⁶⁴ − 1 | Each number gives another variation. With `batch_size` 4 in *Empty Latent*, one run makes four |
| `sound_variation` ᴬ | -1 | -1 to 1 | The same for the sound. -1: as `variation` |

## MAGI-2 Home Match Look

Gives a clip the colors and the grain of another one, so that both fit into one film. Experimental. Connect `video` to *Join Clips* or *Save Video*. [How to use it](../workflows/match-look.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `clip` | — | wire | The clip to change, as a video or as pictures |
| `like` | — | wire | The clip, or a picture, whose look it gets |
| `colors` | 1 | 0 to 1 | How far its colors and its light move towards the other clip |
| `grain` | 1 | 0 to 2 | 1: as much grain as the other clip. Grain that is there is never taken away |
| `contrast` ᴬ | 1 | 0 to 1 | Lower it if the clips show very different places. 0: only the average color and light move |
| `grain_seed` ᴬ | 0 | 0 to 2³² − 1 | Another number gives other grain |
| `fps` ᴬ | 12.5 | 0.1 to 1000 | Only for a clip that comes as pictures |

## MAGI-2 Home Generation

One clip for *MAGI-2 Home Run Together*. It has the inputs of [MAGI-2 Home Sampler](#magi-2-home-sampler) and computes nothing by itself.

Give every generation its own *Text Encode* and *Empty Latent*. With several prompts or a `batch_size` above 1, it counts as several generations.

## MAGI-2 Home Generation (Advanced)

One clip for *MAGI-2 Home Run Together*. It has the inputs of [MAGI-2 Home Sampler (Advanced)](#magi-2-home-sampler-advanced) and computes nothing by itself.

Give every generation its own *Text Encode* and *Empty Latent*. With several prompts or a `batch_size` above 1, it counts as several generations.

## MAGI-2 Home Generation (Custom)

One clip for *MAGI-2 Home Run Together*, with the inputs of ComfyUI's *SamplerCustomAdvanced*. It computes nothing by itself.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `noise`, `sampler`, `sigmas` | — | wire | From ComfyUI's own nodes |
| `guider` | — | wire | Made with `MODEL` of *MAGI-2 Home for KSampler*. Several generations may share one |
| `latent_image` | — | wire | From *Empty Latent*. With a `batch_size` above 1, it counts as several generations |

## MAGI-2 Home Run Together

Computes several clips in one run, each with its own prompt, size, length, frame rate, steps, seed and sampler. They share the reading from the SSD: with a slow SSD that saves time, with a very fast one little.

Connect one *Generation* per clip. To add a clip, copy a *Generation* with its prompt and latent and paste with Ctrl+Shift+V, which keeps the wires.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `generation_1`, `generation_2` … | — | wire | Up to 100, from the *Generation* nodes. Each clip can have its own LoRAs. The memory settings of the first one's *Load Model* count for all. Clips with another model file run after the others. A new slot appears when the last one is connected |
| `at_once` ᴬ | 0 | 0 to 100 | How many are computed at the same time; when one is finished, the next one starts. 0: as many as are fastest and fit on the card. Your own number is always tried first; if the card gets full, fewer are computed at once |

`latents` goes to one *Decode* and one *Save Video* for all. `report` has a line per clip and the time of the run. If a clip fails, the others go on, and the report says why.

Every clip gets the same bits as in a run of its own. It can still differ a little from the one made alone if the pieces for all clips don't fit (the report says so), with *dpm_adaptive*, and with `bits` at *rise*.

## MAGI-2 Home for KSampler

Turns MAGI-2 into a `MODEL` for ComfyUI's *KSampler*, *SamplerCustomAdvanced* and other nodes. Use euler, simple, 16 steps, cfg 1.

ComfyUI makes the noise, so a seed gives another clip than in *MAGI-2 Home Sampler*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model` | — | wire | From *Load Model* or *Load LoRA* |
| `text_encoder` | — | installed files | What `CLIP` uses, for ComfyUI's *CLIP Text Encode* |
| `quality` | balanced | fast, balanced, best, full | As in *MAGI-2 Home Sampler* |
| `bits` ᴬ | auto | text | As in *MAGI-2 Home Sampler (Advanced)* |
| `audio_shift` ᴬ | 3 | 0.01 to 1000, steps of 0.1 | higher: more steps at high noise, for the sound |
| `ref_latents` | — | wire | From *Encode References* |

`audio_vae` decodes the sound with ComfyUI's own nodes.

## MAGI-2 Home Attention

Makes long or large clips faster. Experimental. MAGI-2 compares every part of a clip (token) with every other, which is called attention; this node leaves out the comparisons that matter least. It changes the picture a little, and can change what happens. Without this node, and with `method` on full and `nearby_seconds` at 0, nothing is left out. Connect it between *Load Model* or *Load LoRA* and the sampler.

Choose `method`; the node sets the rest, and the report shows what it used. The node shows only the inputs that the method uses. Values that you set stay, also hidden ones and those in saved workflows. If something runs differently from what you chose, the first lines of the report say CHANGED and why.

It is faster only when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. *Time Estimate* counts it. Sound and text always use full attention.

- **mamad 0.7**, our own, for RTX 50: compares about 1 in 5 pairs exactly, chosen token by token in every step; the rest counts through averages. Sound, text and references are always exact, and the first frame gets more pairs than the rest. Clips of more than 5 seconds at 12.5 fps, larger than 1280×720, with many references or computed in pieces use version 0.5 instead. Version 0.6 runs on RTX 30 and 40, in very small clips, and when the card has no room for 0.7. The report says so. On older cards it is much slower than full attention. If you see specks or dark spots, use full. [Mamad-Attn](../workflows/attention.md#mamad-attn)
- **mamad 0.5**: for RTX 30, 40 and 50. Saved workflows keep it and give the same clip. In API files it is written `mamad`.
- **sol**, **spark** and **spark adaptive** need a current ComfyUI. Parts of references can be left out. A clip that is computed in pieces gets full attention, and a clip that has begun cannot change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error.
- **flash (exact)**, **sageattention 2 (8-bit)**, **sageattention 3 (4-bit)** and **kitchen (8-bit)** leave nothing out: another package computes full attention, in all steps and layers. If the package is missing, the clip gets our own full attention, and the report gives the command to install it. In pieces, too, our own computes. [Compared](../workflows/attention.md#full-attention-from-other-packages)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `method` | full | full, mamad 0.7, mamad 0.5, sol, spark, spark adaptive, flash (exact), sageattention 2 (8-bit), sageattention 3 (4-bit), kitchen (8-bit) | mamad 0.7 chooses single tokens to compare exactly. sol does so with the blocks of 64 tokens that score high. spark groups similar tokens first and keeps a fixed share of the blocks. spark adaptive groups them and chooses by `tau`. |
| `tau` ᴬ | 0 | -10 to 10, steps of 0.05 | For sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. 0: automatic, 0.9. For a real 0, type 0.01 |
| `tau_noise` ᴬ | -1 | -1 to 10, steps of 0.05 | For sol and spark adaptive, `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps. -1: automatic, 0 |
| `keep` ᴬ | 0 | 0 to 1 | For spark, the share of the blocks that stay exact. Lower: faster and further from full attention. 0: automatic, 0.3 |
| `extra_tokens` ᴬ | auto | auto, 256, 192, 128, 64, 0 | For sol, single tokens that stay exact beside the blocks. auto: 256 |
| `first_step` ᴬ | 0 | 0 to 10000 | The steps before it use full attention. 0: automatic, step 7 of 16, 4 of 8 or 3 of 6; step 1 with the four that leave nothing out. The first steps decide what happens in the clip. 1: more speed, but the clip will differ from the one with full attention |
| `last_step` ᴬ | 10000 | 1 to 10000 | The steps after it use full attention. 10000: none |
| `full_layers` ᴬ | auto | text | Layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`. Empty: none, except with mamad 0.5, where 0, 1, 38 and 39 always do. auto: the method chooses, and the report shows which |
| `nearby_seconds` | 0 | -1 to 60, steps of 0.5 | For clips of 10 to 30 seconds, also with `method` on full. In the second half of the steps, each moment of the picture sees only so many seconds before and after it, and all sound, text and references. There it takes the place of `method`. Lower: faster. Try 4. 0: off. Experimental |
| `model` | — | wire | From *Load Model* or *Load LoRA*. The output goes to the sampler |

## MAGI-2 Home Shortcuts

Experimental. Speed before quality: some steps take results of an earlier step instead of computing them again. It goes between *Load Model*, or *Load LoRA*, and the sampler. [Which one to choose](../workflows/shortcuts.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `shortcut` | off | off, balanced, fast, turbo | *balanced*: every second step from step 5 on takes the experts' results of the step before and reads nothing from the SSD. *fast*, *turbo*: a step takes nearly everything from the step before, sound included, if the clip has hardly changed |
| `first_step` ᴬ | 0 | 0 to 10000 | The first step that may take a shortcut. 0: step 5, with turbo step 4 |
| `last_step` ᴬ | 0 | 0 to 10000 | The last step that may take one. 0: with balanced all but the last step, with fast all but the last 3, with turbo all but the last 2 |
| `in_a_row` ᴬ | 0 | 0 to 10000 | How many steps one after the other may take one. 0: 1, with turbo 2 |
| `change` ᴬ | 0 | 0 to 10 | For fast and turbo: how much the clip may have changed. Higher: more shortcuts, less exact. 0: 0.065 with fast, 0.08 with turbo |
| `model` | — | wire | From *Load Model* or *Load LoRA* |

## MAGI-2 Home Small Steps

Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Experimental. An example: *30 seconds at 1280×720*, `magi2_home_30_seconds.json`.

For two smaller sizes, connect the node twice.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `small_steps` | 4 | 0 to 10000 | How many steps are small, counted from the start of the clip, also in a second node. More: faster and a little softer. The last step always has the clip's own size. 0: none |
| `scale` | 0.75 | 0.01 to 1, steps of 0.05 | Width and height of the small steps, as a part of the clip's own. 0.5 damages fine details if it is used for more than the first step |
| `vae` | — | wire | `wan2.2_vae.safetensors`, from *Load VAE*. It enlarges the clip |
| `upscaler` | wan2.2_latent_upscaler_v4_mamad8.safetensors | files in `models/latent_upscale_models`, picture upscaler (mamad8), pixels | What enlarges the clip. [wan2.2_latent_upscaler_v4_mamad8.safetensors](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) is ours and needs no decoding: 2.4 s. It needs ComfyUI's own *Load VAE* with `wan2.2_vae.safetensors`. If it is missing, press *Download* (234 MB). pixels and *picture upscaler (mamad8)* need no file, but decode the clip and encode it again: 5.4 s. Both times are for 5 s of video at 1280×720 on an RTX 5090. Older files that are on your PC stand at the end of the list |
| `detail` ᴬ | 0 | 0 to 1, steps of 0.05 | For older workflows with v2 or v3: how much of v1, our first upscaler, is mixed in. It is crisper, but lines get less clean. 0: nothing. v4 does not need it. Needs the file of v1 too |
| `light` ᴬ | 0 | 0 to 3, steps of 0.1 | How far light and color go to what MAGI-2 has at this size. 0: as the upscaler makes them. 1: all the way. Higher: further. Best: 1 after the first step, 0.3 later. With a first or last picture, a clip before or a kept area it does nothing. |
| `model` | — | wire | From *Load Model*, *Load LoRA*, *Attention* or another *Small Steps* |

## MAGI-2 Home Encode Clip

Prepares a finished video, from any model or camera, for *Refiner*. *Decode* gives its sound back unchanged.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `fps` ᴬ | 12.5 | 0 to 1000, steps of 0.5 | The clip is brought to this rate, and *Refiner* doubles it. 0: as the clip |
| `width` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the clip, at most 1280×720 in area |
| `height` ᴬ | 0 | 0 to 16,384, steps of 16 | 0: as the clip, at most 1280×720 in area |
| `video` | — | wire | From *Load Video* or *Create Video* |
| `vae` | — | wire | `wan2.2_vae.safetensors` |

## MAGI-2 Home Refiner

Makes a finished clip about twice as large and gives it twice the frames, in one step. The sound stays. It goes between the sampler and *Decode*, and needs [two files](../workflows/refiner.md#download-by-hand): press *Download* in the node.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `refiner` | auto | auto, installed files | A file from `models/diffusion_models/magi2_refiner`. auto: BF16 (13.5 GB) if it is there, otherwise INT8 (7 GB) |
| `size` | about 2.1 times | about 2.1 times, 2 times, same size, 2560 x 1440, 3840 x 2160 | about 2.1 times: the sizes that the refiner learned, 896×512 becomes 1920×1088. 2 times: exactly twice. same size: only twice the frames. 2560 x 1440, 3840 x 2160: experimental, the clip keeps its shape |
| `seed` | 42 | 0 to 2⁶⁴ − 1 | Another number gives other fine details |
| `noise` ᴬ | 220 | 1 to 998 | How much is drawn anew. The refiner learned 220. Less stays closer to the clip |
| `text` ᴬ | plain prompt | plain prompt, as in the sampler | plain prompt: encoded once more, in the form that the refiner learned. as in the sampler: saves these seconds |
| `seconds_at_once` ᴬ | 0 | 0 to 10,000, steps of 0.5 | How many seconds of the clip are computed together. 0: the whole clip if the card has room, otherwise parts that overlap |
| `picture_parts` ᴬ | 0 | 0 to 64 | In how many overlapping parts the picture is computed. More need less RAM. 0: whole, and at 2560×1440 and 3840×2160 in parts if the RAM has no room |
| `one_step_lora` ᴬ | auto | auto, installed files | The LoRA with which one step is enough. auto: the one that *Download* brings. Others: in `models/loras`, with "refiner" in the name of the file or folder |
| `refine` | on | on, off | Off: the clip passes through unchanged, for quick tries |
| `samples` | — | wire | From the sampler, also several clips |
| `positive` | — | wire | The same prompt as for the sampler |

## MAGI-2 Home Decode

Turns what the sampler made into pictures and sound. Connect `images`, `audio` and `fps` to *Create Video*. Several clips become several videos.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `samples` | — | wire | `latent` from any sampler, also from MAGI-2-ComfyUI |
| `vae` | — | wire | The Wan 2.2 VAE |
| `video` ᴬ | all | all, 1 to 100 | The number of one video to decode, if the sampler made several |
| `drop_last_frames` ᴬ | on | on, off | Every clip gets two more frames, which nearly stand still; they are removed here with their sound. With `last_frame` it is four, and without a `first_frame` also the beginning that it needs. *VAE Decode* keeps them |
| `treble_db` | 0 | 0 to 6, steps of 0.5 | More treble for a dull sound. Try 3. Also changes your own sound from `guide_audio`; in a continued clip, only the new part |
| `even_loudness` | off | on, off | Lifts quiet words and lowers loud passages, in each clip |
| `decoding` ᴬ | auto | auto, fast, same as before | auto: faster on RTX 50, with nearly the same picture. fast: also on RTX 30 and 40. same as before: ComfyUI's own way |
| `clean_cuts` ᴬ | on, in older workflows off | on, off | Where one shot changes to the next, some pictures can show both over each other, or a crossfade of up to a second comes that nobody asked for: where that is clear, clean pictures beside them take their place. A crossfade that your prompt asks for stays. Off keeps them all |
| `tile_size` ᴬ | 0 | 0 to 16,384, steps of 16 | The most pixels on each side that are decoded at once. Smaller needs less of the card and takes longer. 0: the whole picture if the card has room, otherwise tiles |

If decoding fails, the clip is saved in `output/latents`; *Load Latent* reads it.

## MAGI-2 Home Save Clip

Saves a clip as H.264, H.265 or ProRes in ComfyUI's folder `output`, with a number behind its name. Takes the place of *Create Video* and *Save Video*. H.265 and ProRes need FFmpeg; without it, the clip becomes H.264.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `codec` | H.264 | H.264, H.265, ProRes | H.264 plays everywhere, H.265 makes smaller files, ProRes is for video editors |
| `quality` | high | small, normal, high, very high | Higher keeps more detail and makes a larger file |
| `fits_discord` | off | on, off | The best H.264 quality under 10 MB. Replaces `codec`, `quality`, `ten_bit` and `sound`. Takes a little longer |
| `filename_prefix` ᴬ | MAGI-2 | text | The name before the number |
| `ten_bit` ᴬ | off | on, off | Finer gradients, if your player shows them. ProRes always has them |
| `sound` ᴬ | AAC | AAC, lossless | AAC for sharing, lossless for editing |
| `show_settings` | off | off · on · on, with the seed | A line below the picture: size, seconds, steps, LoRA strength, attention, card and the time from *Run* to the finished clip. The picture stays as it is |
| `keep_workflow` ᴬ | on | on, off | Puts prompt and workflow into the file. The file then also tells your card, RAM, SSD speed and the time of each step. Off: before you share private settings |
| `while_decoding` ᴬ | off | on, off | Experimental. The pictures go from the decoder straight into the file: both at once, and much less RAM for a long clip. Same pictures. For `images` that comes straight from *Decode* and goes nowhere else |
| `encoder` ᴬ | processor | processor, graphics card | *graphics card*, experimental: its own video encoder writes H.264 and H.265, with another file size. If it can't, the processor does it |
| `also` ᴬ | nothing | nothing, GIF, WebP, single pictures, sound alone | A further file beside the clip. GIF: at most 640 pixels wide. single pictures: PNG, without subtitles and settings. sound alone: WAV. None of them holds the workflow |
| `images` | — | wire | From *Decode* |
| `fps` | — | wire | From *Decode*, so that picture and sound stay together |
| `audio` | — | wire | From *Decode*. Empty: a silent clip |
| `subtitles` | — | wire | Drawn into the picture. The text of an SRT file, with its times. Or one subtitle in each line: they then share the length of the clip |

## MAGI-2 Home Cut Clip

Keeps the good seconds of a clip, makes a loop of them, or changes their speed. Example: `magi2_home_cut.json`. [How to use it](../workflows/cut.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `from`, `to` | 0 | 0 to 36,000 | The seconds to keep. `to` 0: the end of the clip |
| `loop` | off | off, cut, blend | For a clip that repeats. cut: start and end move to two moments that look alike. blend: the end also passes into the start |
| `speed` | 1 | 0.05 to 20 | 0.5: half as fast. 2: twice as fast. All frames stay; the frame rate changes |
| `loop_search` ᴬ | 1 | 0 to 60 | Seconds that start and end may move for a loop. Higher: a better match, perhaps a shorter clip |
| `blend_seconds` ᴬ | 0.4 | 0 to 10 | How long the end passes into the start |
| `keep_pitch` ᴬ | on | on, off | At another speed, voices and music keep their pitch. Off: like a tape |
| `fps` ᴬ | 12.5 | 0.1 to 1000 | Only for a clip that comes as frames. Connect `fps` of *Decode* |
| `video` | — | wire | From *Load Video* or *Decode* |
| `audio` | — | wire | The sound of a clip that comes as frames. Beside a video, it replaces the video's own |

## MAGI-2 Home Join Clips

Joins clips, from any program, into one film. Connect *Save Video*. Example: `magi2_home_join.json`. [How to use it](../workflows/join.md)

The first clip decides size and frame rate. A clip without sound stays silent at its place.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `folder` | empty | text | All videos of this folder, in the order of their names, after the connected clips. A full path, or a folder in ComfyUI's output or input folder. Save the film into another one, or it is part of the next film |
| `transition` | cut | cut, dissolve, through black | dissolve: the clips overlap, so each transition makes the film shorter. through black: half of the time at the end of one clip, half at the start of the next |
| `seconds` | 0.5 | 0 to 60, steps of 0.1 | How long a dissolve or *through black* takes, at most half of the shorter clip |
| `frame_fit` | pad | pad, crop | For clips of another shape. pad: black bars. crop: fills the picture |
| `same_loudness` | on | on, off | All clips as loud as the first one with sound, changed by at most 12 dB |
| `quality` | high | high, lossless | high: MP4, plays everywhere. lossless: a large MOV for further editing |
| `cut_start`, `cut_end` ᴬ | empty | text | Seconds to cut off each clip: `0.5, 0, 1`. One number: for all clips |
| `sound_fade` ᴬ | 0.02 | 0 to 5, steps of 0.01 | For *cut*: seconds in which one sound passes into the next, against clicks |
| `width`, `height` ᴬ | 0 | 0 to 16,384, steps of 2 | 0: those of the first clip |
| `film_fps` ᴬ | 0 | 0 to 1000 | Frames per second of the film. 0: those of the first clip |
| `fps` ᴬ | 12.5 | 0.1 to 1000 | Only for clips that come as frames. Connect `fps` of *MAGI-2 Home Decode* |
| `clips` | — | wire | Videos or pictures, in the film's order. A new slot appears when the last one is connected. Several clips from one *Decode* need only one slot |
| `audio` | — | wire | The sound of clips that come as frames |

[What stays unchanged, bit for bit](../workflows/join.md#what-stays-unchanged)

## MAGI-2 Home Try Values

One Run makes everything behind this node once for every value. *Compare Clips* shows the results with their values. Connect `value` to a setting of any node. Example: `magi2_home_try_values.json`. [How to use it](../workflows/try-values.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `values` | empty | text | `0.4, 0.6, 0.8` or `euler, lcm`. `1-4`: 1, 2, 3, 4. `0.2-0.8:0.2`: in steps of 0.2. `on, off`: a switch. `all`: every choice of a menu. Prompts: one per line |
| `place` ᴬ | auto | auto, columns, rows | With two of these nodes: where its values stand. auto: the first in columns, the second in rows |

## MAGI-2 Home Night List

Experimental. Makes one clip per row of a list, with the workflow around it. No wires. [How to use it](../workflows/night-list.md)

| Setting | Default | Range | What it does |
|---|---|---|---|
| `list` | empty | text, up to 1,000 rows | One prompt per line; for longer ones, a line `---` between them. Or a table with names in its first line: `prompt`, `seed`, `seconds`, `size`, `picture`, `video`, `sound`, `name`, or any setting of the workflow |
| `folder` | Night list | text | The folder in ComfyUI's `output` for the clips |
| `together` ᴬ | 1 | 1 to 32 | So many clips share one Run if only their prompts differ, and the weights are read once for all of them. 1: every clip alone |

## MAGI-2 Home Compare Clips

Several clips in one video, each with its name below it. Connect *Save Video*. Example: `magi2_home_compare.json`.

Sizes, lengths and frame rates may differ: a shorter clip holds its last picture.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `names` | empty | text | One line per clip, for example its settings |
| `layout` | auto | auto, side by side, one above the other, grid, moving line, difference, one after the other | auto: as large as possible on a PC and on a phone. moving line: the clips lie on each other, a line moves between them. difference: what each clip has other than the first, black is the same. one after the other: each with its own sound |
| `sound_from` | 1 | 0 to 3200 | Whose sound you hear. 0: silent. If that clip has none, the next one that has |
| `zoom` | 1 | 1 to 64, steps of 0.1 | Enlarges the same part of all clips |
| `zoom_x` ᴬ | 0.5 | 0 to 1 | The middle of that part, from 0 (left, top) to 1 (right, bottom) |
| `zoom_y` ᴬ | 0.5 | 0 to 1 | The middle of that part, from 0 (left, top) to 1 (right, bottom) |
| `zoom_shows` ᴬ | only the part | only the part, whole picture and part | Only the part, or the whole picture and the part |
| `line_seconds` ᴬ | 4 | 0 to 3600, steps of 0.1 | How long the moving line takes to both sides and back. 0: it stays in the middle |
| `difference_strength` ᴬ | 4 | 0.1 to 255, steps of 0.1 | How much brighter the difference is shown |
| `name_size` ᴬ | 1 | 0 to 10, steps of 0.1 | 0: no names |
| `width` ᴬ | 0 | 0 to 16,384, steps of 2 | Of the whole video. 0: the clips keep their size, up to 3840 for all together |
| `fps` ᴬ | 12.5 | 0.1 to 1000 | Only for clips that come as frames. Connect `fps` of *MAGI-2 Home Decode* |
| `columns` ᴬ | 0 | 0 to 3200 | For auto and grid: how many clips stand beside each other. 0: chosen for you |
| `clips` | — | wire | Videos or pictures. A new slot appears when the last one is connected. Several clips from one *Decode* need only one slot. Sizes, lengths and frame rates may differ |
| `audio` | — | wire | The sound of clips that come as frames. Beside videos only, it replaces the sound |

## MAGI-2 Home Save Latent

Saves video and sound as they come from the sampler, before *Decode*. [*Load Latent*](#magi-2-home-load-latent) opens them again. The numbers stay exactly as they are, so the decoded clip is the same. 5 seconds at 1280×720 take about 12 MB.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `samples` | — | wire | Either output of the sampler. All clips of a batch go into one file, clips of different sizes into one each |
| `filename_prefix` | MAGI-2 | any name | The file's name in `output/latents`. A number is added. `fox/take` goes into the folder `fox` |
| `keep_workflow` ᴬ | on | on, off | The file holds the workflow with your prompt: drop it on the page to open it. Turn off before sharing private settings |

## MAGI-2 Home Load Latent

Loads clips from *Save Latent*, and those that *Decode* saved because it failed.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `file` | — | saved clips | From `output/latents`, the newest first. Clips whose decoding failed come last. A new file appears after pressing *R* |

`samples` goes to *Decode* or *Refiner*. `latent` goes to a sampler: to change the clip with `denoise` below 1, or to do the steps that are missing.

## MAGI-2 Home Sampler (old)

The sampler of version 1, kept for saved workflows. For new ones, use *MAGI-2 Home Empty Latent* and *MAGI-2 Home Sampler*, which explain the same settings.
