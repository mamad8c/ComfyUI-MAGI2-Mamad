Makes the clip, picture and sound together. It works like ComfyUI's *KSampler*, without `cfg` and without a negative prompt, which MAGI-2 doesn't use.

The line at the bottom says how long the clip will take, or what is missing, with a button that repairs it. Click the line for details.

`report` says for every step the bits, the GB read and the time, and lists what was chosen automatically.

- **`seed`** (default 42): the clip. The same seed gives the same clip only with the same version on the same kind of card
- **`steps`** (default 16): the model is made for 16. Fewer only with a LoRA made for it. Each step takes the same time
- **`sampler_name`** (advanced, default euler): euler is the model's own. uni_pc, res_multistep and dpmpp_2m also use the steps before, in the same time. heun and others compute the model twice per step
- **`scheduler`** (advanced, default simple): how the noise falls. simple is the model's own
- **`denoise`** (advanced, default 1): 1 makes a new clip. Lower keeps more of the clip in `latent_image`. The number of steps stays the same
- **`quality`** (default balanced): average bits per expert weight. *fast* 1.4, *balanced* 1.58, *best* 2.25. The first of 16 steps takes 1. *best* reads 40% more: 2% longer steps with 11.5 GB/s (RTX PRO 4500). *full*: 4 in every step, reads 2.5 times as much, for an SSD with 7 GB/s or more
- **`model`** (wire): from *Load Model* or *Load LoRA*
- **`positive`** (wire): the encoded prompt; for several clips, all prompts
- **`latent_image`** (wire): from *Empty Latent*, or a clip to change
- **`ref_latents`** (wire): from *Encode References*

After every step, the node plays the clip as a small, soft picture. It is sharper with a small decoder, `lighttaew2_2_v2.safetensors` by lightx2v in `models/vae_approx`. *Download* in *Load Model* brings it with the other files. ComfyUI's setting *Live preview method* switches it off.

*Take it now* ends the clip after the current step and keeps what is there, picture and sound: softer than the full clip, and rough before the middle of the steps. The file's name says after which step. *Make the full clip* then goes on from the finished steps.

Each expert gets 1, 2 or 4 bits, by what it added to the clip one step earlier. Up to 64 reads run at once.

`latent` goes to *Decode* and to ComfyUI's nodes, `samples` to the decoders of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper.
