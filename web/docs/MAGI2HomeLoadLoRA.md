Adds a LoRA made for MAGI-2, between *Load Model* and the sampler. Several in a row are combined.

**8 steps instead of 16:** `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` by Alissonerdx, a work in progress. *Download* in *Load Model* fetches it (184 MB). Set `strength_model` 0.8, `skip_layers` 0,1, `steps` 8, euler. Alissonerdx's newer file with the same name (113 MB) already lacks layers 0, 1, 38 and 39.

Faster, but below the quality of 16 steps. With this LoRA and fewer than 8 steps, movement and detail suffer.

**6 steps instead of 16:** `magi2_ludicrous_preview_lora_bf16.safetensors` by RadixArk, a preview (1.2 GB). Choose it, and *Download* appears in this node if it is missing. Set `strength_model` 1, `first_step` 1, `steps` 6, euler.

**Start without the LoRA:** with `steps` 10 and `first_step` 5, steps 1 to 4 run without it and 5 to 10 with it. Movements and hard cuts then stay closer to those without the LoRA.

**A better sound:** `magi2_sound_lora_v3_mamad8.safetensors` (491 MB) makes water, footsteps and other noises cleaner, and the picture stays exactly the same. Choose it in a second *Load LoRA* behind the first: it sets itself, and *Download* appears in this node if the file is missing.

**Several sets in one file:** some LoRAs hold other weights for the first steps than for the last. Load the file once: every step gets its set, and the report names them. `strength_model` counts for all of them.

Below 10 steps, every expert gets at least 2 bits (`min_bits` in *Load Model*), because experts at 1 bit left colored streaks. Typed `bits`, such as `1.58*8`, switch this off.

- **`model`** (wire): from *Load Model* or another *Load LoRA*
- **`lora_name`**: a file from `models/loras` or `models/magi2/loras`. From any other folder: right-click the node, *Files from another folder*. It costs 0.2 s per step at 896×512 and 0.4 s at 1280×720 (rank 32, 5 s, RTX 5090). If a LoRA names its own strengths, they are filled in when you choose it. What you typed stays
- **`strength_model`** (default 1): how strongly it works. 0 switches it off, unless `sound_strength` is a number
- **`skip_layers`** (advanced, default empty): layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1,38,39` or `0-1,38-39`. `38:0.5` gives layer 38 half of the strength. `auto` leaves out the layers known to do harm: 0 and 1 in Alissonerdx's DMD2 v3 and v4, none in other files. The report names them
- **`first_step`** (advanced, default 1): the LoRA works from this step on. The steps before it run without it and are as long as in a clip of 16 steps, unless a LoRA for few steps, such as v3 or Ludicrous, works there already. Only the scheduler *simple* changes the length of the steps
- **`last_step`** (advanced, default 10000): the LoRA works up to this step. 10000: to the end
- **`sound_strength`** (advanced, default same): how strongly the LoRA changes the sound: voices, noises, music. same: as `strength_model`. Or a number from -100 to 100. Sound good, picture too harsh: lower `strength_model` and write the old number here. With `strength_model` 0, it works on the sound alone. The picture can still change a little, because the model makes both together
- **`start_percent`**, **`end_percent`** (advanced, default 0 and 1): from where to where in the steps the LoRA works, for any number of steps. 0 to 0.75 is steps 1 to 3 of 4, or 1 to 6 of 8. The steps keep their length
- **`sound_when`** (advanced, default with the picture): when the LoRA changes the sound. For a LoRA of the sound, with `strength_model` 0. *beside the picture*: in the same steps, but only the sound changes, and the picture stays exactly as it is without the LoRA. Almost no extra time. *after the picture*: the same picture too, but after the last step, four more steps make the sound anew. 5 s at 896×512 took 30 s longer (RTX 5090). Experimental
