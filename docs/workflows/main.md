# The main workflow

You write what happens, MAGI-2 makes up to 30 seconds of video with sound in one go: 720×512, 6 steps with [MAGI-2-Ludicrous](lora-6-steps.md), and our [LoRA for the sound](lora-8-steps.md#a-lora-for-the-sound).

[![Four neighbours blow soap bubbles, race on office chairs and catch a rubber duck as big as an armchair](../../samples/summer_games.webp)](../../samples/summer_games.mp4)

Made with this workflow in 4 min 33 s on an RTX 5090. [Settings](../../samples/README.md#neighbours-summer-games-30-seconds)

**In *Templates*:** *MAGI-2 Main workflow*, or the file `magi2_home_main.json`

**You need** an NVIDIA card with 12 GB or more, 24 GB of RAM and 140 GB on an SSD, or 300 GB for [4 bits](../weights.md).

## Steps

1. In ComfyUI's menu: *MAGI-2*, *main workflow*.
2. Press *Download* in *Load Model*. It fetches all files of the workflow.
3. For a first try, press *Only shot 1* in *Empty Latent*: the prompt describes 30 seconds, this makes its first 8. *Back to 30 s* brings the rest back.
4. Press Run. Before that, the line in *Sampler (Advanced)* says how long it takes on your PC.

## Time

Estimates of [*Time Estimate*](time-estimate.md) for a PC with 64 GB of RAM and an SSD at 7 GB/s, from Run to the MP4:

| Card | 8 seconds | 30 seconds | 30 seconds with [4 bits](../weights.md) |
|---|---|---|---|
| RTX 5090 | 1 min 30 s | 4 min | 4 min 40 s |
| RTX 4090 | 1 min 55 s | 5 min 20 s | 6 min 20 s |
| RTX 5080 | 2 min 10 s | 8 min | 9 min |
| RTX 5070 Ti | 2 min 30 s | 9 min | 10 min |
| RTX 4080 | 2 min 50 s | 11 min | 12 min |
| RTX 3090 | 3 min 25 s | 12 min | 13 min |
| RTX 4060 Ti, 16 GB | 5 min | 22 min | 25 min |
| RTX 3060, 12 GB | 9 min | with nothing else on the card | too long for the card |

[Measured times](../results.md#clips)

## Your own prompt

Keep the form of the example, change what it says:

| Part | What to write |
|---|---|
| First lines | title, duration, style |
| SUBJECT | each person with a name, a look and clothes |
| ENVIRONMENT | the place |
| AUDIO | speech, music, sounds |
| SHOT 1, 2, 3 | start and end, what happens at which second, the camera |
| NEGATIVE CONSTRAINTS | what must not appear |

If two views lie over each other in your clip, give every view a SHOT of its own. If `seconds` and the shots differ, *Empty Latent* says so and offers to change one of them. [More on prompts](../prompts.md)

## Your own people

1. Under the prompt, press *+ Bruno* and choose a picture.
2. Press *Use the picture*. The description of that person becomes this line:

```
ref_1 Named [Bruno]: real face and body, consistent throughout.
```

Up to four people. Another name: change it in this line and in the shots. To leave a person out again, press *✓ Bruno*. Every picture makes each step longer.

**A voice:** press *+ Voice*, choose 2 to 30 seconds of one person who speaks, then press *Add a line for it*. In the shot, write who speaks: `says with the voice from ref_5: "Come in!"` The example forbids speech in AUDIO and in NEGATIVE CONSTRAINTS: change both. [More on voices](references.md#a-voice)

## Your own beginning, end or sound

The buttons are in *Empty Latent*:

| Button | What it does | In the prompt |
|---|---|---|
| *+ First picture* | the clip starts with your picture and takes its shape | what happens from there |
| *+ Last picture* | the clip ends with it. Same shape as the first one | how it gets there |
| *+ Your sound* | the clip keeps your sound, and lips follow it. Set `seconds` to its length | the words that one hears |

*Your sound* is used as it is. *Voice* says new words.

## Go on with a finished clip

Under the clip in *Save Video*, press *Continue it*, *Change some seconds* or *Improve it*. The example for it opens with your clip.

## I want …

| | Setting | Node |
|---|---|---|
| a shorter or longer clip | `seconds`, and the shots in the prompt | *Empty Latent* |
| a video for the phone | `shape` 9:16 | *Empty Latent* |
| another clip from the same prompt | another `noise_seed` | *Sampler (Advanced)* |
| more speed, less exact | `first_step` 2 | *Attention* |
| more detail | [30 seconds at 1280×720](30-seconds.md), about twice the time | its own workflow |
| more natural skin | `steps` 16, and *Load LoRA* switched off with Ctrl+B: about three times the time | *Sampler (Advanced)* |
| smoother movement | `fps` 25, about twice the time | *Empty Latent* |
| less RAM used | `ram_gb` | *Load Model* |

## What the workflow sets, and why

These nodes stand to the right of the video. *More settings* in a node shows the rest.

| Setting | Node | Value | Why |
|---|---|---|---|
| `strength_model`, `skip_layers` | *Load LoRA* | 1, empty | with [MAGI-2-Ludicrous](lora-6-steps.md), 6 steps are enough |
| `strength_model`, `sound_when` | *Sound LoRA* | 1, *beside the picture* | cleaner water, footsteps and other noises. The picture stays the same |
| `method`, `first_step` | *Attention* | `mamad 0.5`, 4 | the early steps decide what happens and see everything, [Mamad-Attn](attention.md#mamad-attn) from step 4 saves time |
| `small_steps`, `scale` | the two *Small Steps* | 1 and 0.5, then 4 and 0.75 | step 1 at half the size, steps 2 to 4 at three quarters: this saves time too |
| `upscaler` | the two *Small Steps* | v4 | enlarges the clip in latent space, without decoding it. [Compared](small-steps.md#which-upscaler) |
| `light` | the two *Small Steps* | 1, then 0.3 | gives the clip nearly the light of one made at full size |
| `steps`, `bits` | *Sampler (Advanced)* | 6, `4*6` | 4 bits per weight in every step, if the file has them. On a slow SSD: `2.25*6` |
