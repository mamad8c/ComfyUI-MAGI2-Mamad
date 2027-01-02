# Changelog

## 2.9.14

**New**

- *Download* in *Load Model* shows two files on top: 4 bits, the best picture, for an SSD with 7 GB/s or more, and 1.5 bits for a slower SSD or a small disk. [Which weights?](weights.md)
- `quality` has one more choice, *full*: with our own file, every step takes 4 bits. By calculation, it reads 2.5 times as much as *balanced*

**Better**

- `model` on auto takes a file with 4 bits or more instead of a smaller one, if both are there and the SSD reads 7 GB/s or more. The same seed then gives another clip: to keep the old one, choose the smaller file by name
- *Time Estimate* knows Alissonerdx's file with 4 bits
- Lines with numbers, such as *Weights: QTIP, 2 bits*, are in your language. Until now they stayed English
- `installer.py --check` says whether the drive is fast enough for 4 bits
- The report says if the same LoRA file works twice in a step, and if a LoRA for the sound also changes the picture

**Fixed**

- A second LoRA that starts later no longer changes the steps before it, if a LoRA for few steps, such as MAGI-2-Ludicrous, works in them already

## 2.9.13

**New**

- *Load Model*: with `experts` on *half*, every step reads only the half of the experts that it needs most. 5 seconds at 896×512 took 90 instead of 189 seconds, with INT8 ConvRot and MAGI-2-Ludicrous on an RTX 5090. For single shots: fast faces can break, and cuts can blur. [Fewer experts](workflows/fewer-experts.md)

**Better**

- The main workflow makes 30 seconds in 6 steps instead of 8, with MAGI-2-Ludicrous, and has the LoRA for the sound. It's faster, and water, footsteps and other noises are cleaner. Workflows that you saved stay as they are
- The SSD is read in the way that is fastest on your PC. The first clip tries several ways, and the console shows their speeds
- *Decode*: a crossfade between two shots that nobody asked for becomes a clean cut, up to a second long. One that your prompt asks for stays. To keep them all: `clean_cuts` off
- The line of each step says what the SSD really gave in it, such as *SSD 3.8 GB/s in this step (6.7 measured)*. Until now it was the speed from the test or from `ssd_gb_s`. The line that opens in the sampler shows it too
- The list of *Download* says in your language what each file does
- Notes and titles of our workflows are in your language again after a slow start of the page. One slow answer had left them in English until the next reload
- *8 steps* and *6 steps*: *Load VAE* is no longer hidden while the sound LoRA is missing

## 2.9.12

**New**

- [A LoRA for the sound, v3](workflows/lora-8-steps.md#a-lora-for-the-sound): water, footsteps and other noises come out cleaner, and the picture stays exactly the same. It is in our workflows for 8 and 6 steps, and *Download* fetches it (491 MB)
- *Load LoRA* and *Load LoRA (KSampler)*: with `sound_when` *beside the picture*, a LoRA changes only the sound. Our LoRA for the sound sets this by itself, in ComfyUI's own *Load LoRA* too
- [*Edit a picture by text*](workflows/edit-picture.md), a workflow in *Templates*: changes what you ask for and keeps the rest as it is, in 8 steps
- [*Text to picture, several at once*](workflows/still-pictures.md#several-at-once), a workflow in *Templates*: 4 pictures of 2048×2048 in 135 s, on an RTX 5090 with 94 GB of RAM
- Pictures up to 4096×4096. Before, everything came again after 1,920 pixels, for example a poster's title
- [*Refiner*](workflows/refiner.md) makes a single picture larger too: 896×512 becomes 1920×1088

**Better**

- Edits above 1 megapixel stay close to your picture. Before, they came out harder, more so the larger they were
- A picture that MAGI-2 made, as a reference or first picture with the same seed: every detail came out exaggerated, with hard edges and black dots. Such a run now gets other noise by itself, and so does *New Sound* with the seed of the old sound. The report says so
- If a clip doesn't fit, the sampler says in your language what is missing. It was always English
- *Copy for Discord* and the line of *Save Clip* work with a LoRA that only changes the sound
- *Refiner* and *Decode* also take pictures made with a latent of ComfyUI's own nodes
- *References* no longer says that nothing is connected although something is

## 2.9.10

**New**

- [6 steps](workflows/lora-6-steps.md) with MAGI-2-Ludicrous, RadixArk's new LoRA: a workflow in *Templates*, *MAGI-2 Faster, 6 steps*. 5 seconds at 896×512 took 1 min 12 s on an RTX 5090, loading included
- *Load LoRA* offers MAGI-2-Ludicrous for download (1.2 GB) as soon as a workflow names it. If you choose it in place of Alissonerdx's LoRA, the strength changes by itself, and comes back when you change back

**Better**

- After *Download*, ComfyUI's red frame around the node goes away

## 2.9.9

**New**

- *Load Model* reads Alissonerdx's EntroPacks per expert, those with `perexpert` in their name: 124 to 217 GB, a folder with 41 parts. [Which weights?](weights.md#entropack)

## 2.9.8

**Better**

- [*Run Together*](workflows/different-clips.md) works again. Since 2.8.3 it computed all steps and then stopped with "'Seat' object has no attribute 'numbers'", and since 2.9.1 on a card that is too small for the whole model with "no attribute 'from_ssd'", before the first step

## 2.9.7

**New**

- *Scenes*: if you add the node yourself, *Connect* links it to your workflow with one click. Each scene has a *New shot* switch, for a cut to another place. A line says which scenes the next Run makes and which come later
- *Scenes*, `people`: also for your own pictures from *References*, such as `ref_1 named [Anna]: her face and hair`. Each scene shows whose look it gets
- A node that you add yourself says what isn't connected yet, and *Open the example* shows it in a finished workflow
- *New Sound*: `strength`. Below 1, the words and their timing stay, and only the way they sound is made anew. [How](workflows/new-sound.md#keep-the-words-change-how-they-sound). Experimental
- *Load LoRA*: `sound_when`. With *after the picture*, the picture stays exactly the same, and four more steps make only the sound anew with [our LoRA for the sound](workflows/lora-8-steps.md#a-lora-for-the-sound). 5 s at 896×512 took 30 s longer (RTX 5090). Experimental
- Runs on H100 and H200, for example on a rented machine. On an H200, 5 s at 720×512 with EntroPack 3.4 took 92 s
- [*Shortcuts*](workflows/shortcuts.md): some steps take results of an earlier step instead of computing them again. Faster, with less fine detail. Experimental, off by default

**Better**

- *Load Model*, `experts` auto: the first two steps use all experts, and after that every 2 seconds of the picture count by themselves. So a short shot in a long clip keeps the experts that only it needs. The same seed gives a slightly different clip
- Clips with several shots and *Small Steps*: at a cut, the shot before no longer shines through. Until now it could do so for up to half a second, and a person could look doubled. Where the camera itself moves fast, a few pictures can still show both shots
- *Scenes*, *Continue Clip*: if the new part cuts to another shot, that shot stays as sharp as the model made it. Until now it could turn soft and pale, because it was matched to the shot before
- 30 seconds at 720×512 on a 32 GB card: the last step no longer fills the card, so nothing is computed twice
- Change something after the sampler, such as `treble_db` or the file's name, and press Run again: it takes seconds. On Linux with little free RAM, ComfyUI forgot the finished clip, and all of it was computed again
- Main workflow: the preview no longer covers the finished video. The video has its own place beside the sampler
- *Attention*: the list shows both versions of our own method, `mamad 0.7` and `mamad 0.5` (until now only `mamad`)
- `experts` at 75% or 50%: a new choice of the experts that stay. With 75%, clips that go on from another one (*Continue Clip*, *Scenes*) no longer get light dots on people who move. [Fewer experts](workflows/fewer-experts.md)
- Decoding could stop with an error at a cut whose next shot shone through faintly for more than half a second
- `mamad 0.7`: a clip that went on after a full graphics card or a restart could stop with an error
- A read speed that was measured far too low, for example during a download, no longer stays until you restart ComfyUI: the first step corrects it for the next clip
- *Download weights*: QTIP Mix with 75% or 50% of the experts holds the new choice. Earlier downloads go on working. To use the new choice with them, add the other experts there: 25 GB if you have 88, 51 GB if you have 62

**Changed**

- `experts` at 75% or 50%: the same seed gives another clip, also in your saved workflows. With an earlier download, 75% stays as it was

## 2.9.6

**New**

- *Small Steps*: a new upscaler, v4 (234 MB). One file for every enlargement in place of two, and a sharper picture. It stays in latent space: no decoding, no encoding. [Compared](workflows/small-steps.md#which-upscaler)
- *Scenes*: `people`. Write once how each person or thing looks, one line each. Each scene gets only the lines of those that it names, so that nobody appears where they don't belong
- [A LoRA for the sound](workflows/lora-8-steps.md#a-lora-for-the-sound), experimental v1: clearer voices, fuller footsteps. Choose it in a second *Load LoRA*, and the right strengths are filled in

**Better**

- *Small Steps* with clips that don't fit on the card as a whole, such as 30 seconds at 1280×720: the last steps are faster and need less RAM, because less of the clip goes back and forth between RAM and card
- *Sampler (Advanced)* with your own `sigmas`: the first clip starts sooner, because the weights are read while the prompt is encoded
- *Idea*, and the text for your own AI assistant: every shot now says exactly how many people there are and where each one stands. Otherwise the same person can appear twice
- *Talk*: the last word of a scene is no longer cut off. Finished scenes are made again
- *Improve Clip*, *Change Shape*, *Change Seconds*, *Continue Clip* and *Bridge*: before you press Run, the line in the sampler gives the time for the clip that you loaded. Before, it gave the time for 5 seconds at 896×512
- If a Run can't start, ComfyUI's red message now says why, for example that a file is missing. Before, it said that *Load Model* "rejected the value for experts"
- If files are missing, the line in the sampler and *Load Model* no longer give two different numbers
- *Time Estimate* knows the A100 of Google Colab
- The second Run of a session: the sampler's time before the first step is right. Before, it counted as if every expert had to be read from the SSD again

**Fixed**

- *Scenes*, and *Continue Clip* with `seen_seconds`: no more coloured patches in the first half second of the new part, at larger sizes such as 896×512. With the same seed, new scenes and clips come out differently than in 2.9.5, also in your saved workflows. Finished scenes stay

**Changed**

- *Continue Clip*: new nodes and the example now see the last second of your clip at full size, so that movements go on at the same speed. Before, it was only the last picture. Your saved workflows keep their values
- Our workflows with *Small Steps*, and *Fast* in *Choose Quality*, use v4. The same seed gives a slightly different clip. Your saved workflows with v1, v2 or v3 make the same clip as before; if you don't have the file, v4 takes its place
- *Small Steps*: `detail` stands under *More settings*. With v4 it is not needed
- Long clips, from about 30 seconds at 960×544: Mamad-Attn looks at more of the clip while there is still much noise. The same seed gives a slightly different clip

**Known**

- With `experts` at 75% or 50%, clips that go on from another one (*Continue Clip*, *Scenes*) can get light dots. Use *all* or *auto* there. The sampler's report says so, too

## 2.9.5

**New**

- *Load Model*: `experts_per_token`. With 7 or 6 instead of 8, the card has a little less to do: 145 instead of 154 s for 5 seconds at 896×512 with 6 (RTX 5090). The clip comes out differently, and details can suffer. Experimental

**Better**

- *Change Shape*: a clip in 16:9 becomes 9:16 with a sharp picture all the way to the top and bottom. Before, the new parts stayed blurred. For your saved workflows: set `strength` to 1
- *Camera Move*: the camera makes the move that you choose, and people walk, breathe and look around meanwhile. Open the example again: `latent` now goes straight into the sampler. Your saved workflows stay as they were. A finished clip gets another camera with `strength` 0.75. Experimental
- *Decode*: `clean_cuts` now also finds double pictures where the shots move, and the movement goes on up to the cut instead of standing still
- *Load Model*: 30 seconds at 1280×720 with 32 GB of RAM. If the RAM is too short, part of the model stays on the SSD by itself (the first time it writes 19 GB there)
- Still pictures (`seconds` at 0) no longer have a pattern of fine dots. They look different than before, also with the same seed
- *Scenes*: voices change less from one scene to the next, because the next scene hears the last 5 seconds
- The next Run of the same workflow starts about 7 seconds sooner, if it has only our nodes and ComfyUI's own: the part of the model that every step needs stays on the card. *Unload Models* gives the card back, and other models get their room by themselves
- *Empty Latent* says when `seconds` is over 30: clips that long in one go still show coloured stains. *Scenes* and *Continue Clip* make longer films

## 2.9.4

**New**

- Runs on an A100, for example on Google Colab: 5 seconds at 896×512 in 3 min 54 s, the first clip in 8 min 13 s. Experimental. [On Google Colab](google-colab.md)

**Better**

- *Scenes*: the movement no longer slows down where the next scene begins, and the light stays the same. For your saved workflows: set `seen_seconds` to 1 and `memory_seconds` to 0

**Changed**

- A workflow that asks for a model or a text encoder you don't have now runs with the one you have, and a line says so. A file that lies in another folder on your PC is found by itself
- *Download* is one button. Other weights are under *Choose other files*
- *Save Clip*: if a codec doesn't work on your PC, your clip is saved as H.264 instead of ending in an error. It also works without FFmpeg
- *Refiner*: if your card has no room for it, you get the clip as it was. The next Run repeats only the refiner
- *Run Together*: if the card is too full, it makes fewer clips at once instead of stopping
- *Join Clips*: a broken file in the folder is left out and named
- *Idea*: a writer that gives no prompt is asked once more. One that isn't installed is replaced by *auto*
- A reference node with nothing connected no longer stops the clip
- The main workflow begins with the three steps to your first clip

**Fixed**

- A full card is now called a full card. Before, ComfyUI advised a new driver
- If your PC can't give as much RAM as `ram_gb` asks for, a button sets a lower value
- A LoRA for the sound alone (`strength_model` 0) no longer changes how the picture is computed. With the same seed, such clips come out differently than before
- A node that you open now lies above the one below it

## 2.9.3

**New**

- *Sampler*: `uni_pc`, `res_multistep` and `dpmpp_2m` now do what so far only `euler` could: *Small Steps* with several small sizes, several clips at once, and going on after a stop. Without a LoRA, 8 steps of `uni_pc` come out cleaner than 8 of `euler`, but people who walk fast can dissolve

**Experimental**

- *Load Model*: with `experts` on *auto*, each step reads only the half of the model's experts that it needs most. On a PC that waits for its SSD, clips are done sooner: 5 seconds at 896×512 took 118 instead of 154 seconds on an RTX 5090 with 31 GB of RAM. The clip comes out differently, and details may suffer. For single shots. In stories with several shots, cuts can blur. [How it works](workflows/fewer-experts.md)
- *Download weights* also offers QTIP Mix with 75% or 50% of the experts: 88 or 62 GB instead of 113 GB. The rest can be added later

**Fixed**

- On some PCs a clip stopped with "The system did not let the card use … GB of RAM directly", and ComfyUI advised a new driver. The clip now goes on with less RAM, also if you typed `ram_gb`
- The block for a report in the console showed the text of `negative`. It now only counts its words, as with your other texts

**Changed**

- `uni_pc` in our own *Sampler* nodes now uses MAGI-2's own noise levels. A clip made with it before comes out differently

## 2.9.2

**New**

- *Text Encode*: `negative_from` says when `negative` begins to act. 0: from the first step, if the thing still appears

**Better**

- *Download* in *Load Model* proposes the smallest complete set: 134 GB instead of 338 GB, about 3 hours at 100 Mbit/s. Our own weights are in the list above the button. Files that you have stay in use
- The examples open without a red message where your picture, sound or clip goes. Run says what to choose, with *Choose a file*, and *Leave it out* if the workflow works without it
- From Run to the first step, a line counts the seconds. If the sampler is off the screen, the progress also appears where the clip is saved
- *Idea* says when it wrote fewer scenes than you asked for, with *Write again*
- *Empty Latent* says when *Idea* writes for another length. One press makes both the same
- Last enlargement in *Small Steps*: a newly trained network of ours, `wan2.2_latent_upscaler_v3_mamad8.safetensors` (234 MB). Fine detail such as fur is sharper. The main workflow, the examples and *Choose Quality* use it. Saved workflows keep the one they have

**Known**

- Clips over 30 seconds in one go show coloured stains. Use *Scenes* or *Continue Clip* for longer films. The example of 60 seconds is gone until they are clean

## 2.9.1

**New**

- *Load Model*: `max_ram_gb` sets how much RAM ComfyUI may use in all. The nodes divide it by themselves
- *Scenes*: `ending: yes` above the text of your last scene lets its sound die away instead of cutting it off

**Experimental**

- PCs with 16 GB of RAM: `trunk_from_ssd` *more* reads a part of the model from the SSD in every step. 5 seconds need about half the RAM, take longer and look the same
- `negative` in *Text Encode*: say what the picture should not show, such as text or logos. It acts after the first quarter of the steps, so the scene stays. It works with the 8-step LoRA too
- Stories of up to 2 minutes in one go: `nearby_seconds` in *Attention*, and a new example of 60 seconds
- *Match Look*: a clip gets the colors, the light and the grain of another one, so that both fit into one film

**Faster**

- PCs with much RAM: the weights reach the graphics card sooner. On an RTX 5090, a step for 5 seconds at 896×512 takes about 5.3 instead of 6.9 seconds
- Weights on two or three drives: each drive reads as much as its speed allows, so a slow one no longer holds up the others

**Fixed**

- Main workflow: the *Download* button is no longer hidden behind another node when files are missing
- A clip with references no longer begins with one of your pictures for a moment (`pictures_after` in *Encode References*, on in new nodes and all examples)
- If the model changes the shot where a scene begins, the pictures there are clean now, and *Save Scene* tells you
- *Talk*: the picture jumps to another view less often where the next part begins, and the last word is no longer cut short
- Videos from phones, browsers and screen recorders move at their real speed, in time with their sound, in every node that takes a clip
- `trunk_layers` and `card_gb` typed by hand no longer fill the graphics card's memory when a smaller choice fits
- Windows: the nodes plan only as much RAM as Windows gives to a graphics card
- *Load Model*: if one of our three weight files is missing, `auto` takes another complete model, such as the QTIP Mix, and the report says which file is missing
- If a drive fails once while the weights are read, the nodes read that part again instead of stopping the clip
- `install_windows.bat` accepts a whole drive such as D:\, user names in any alphabet, and works when you drop ComfyUI's Python folder on it

**Known**

- Clips over 30 seconds in one go show coloured stains. Use *Scenes* or *Continue Clip* for longer films
- *Talk*: the voice can change a little where the next part begins

## 2.9.0

**New**

- The main workflow fits on one screen: your prompt, the length, *Download*, the time for your PC and the finished clip. One press each adds a person, a voice, a first or last picture or your own sound
- Every example opens the same way, and can also be used as a simple form without nodes: change from *Graph* to *App* at the top left
- Workflows made with the nodes of Alissonerdx, darkshark or mesmerlord: one press turns them into ours, and a note lists what is different
- *Choose Picture*: make several pictures in one Run, click the best one, and the next Run turns it into a clip
- *Cut Clip*: keep the good seconds of a clip, make a loop of them, or play them slower or faster
- *Mix Sound*: music, noises or a voice under a finished clip. Music gets quieter while somebody speaks
- *Take it now* in the sampler ends a clip after the running step and keeps picture and sound. *Make the full clip* goes on from there
- *Time Estimate* answers "What would help?": your clip's time with more RAM, another SSD, card or weights. One press sets the best values for your PC
- Use model files from any folder or drive: right-click a node that loads files, *Files from another folder*, and paste the path once

**Experimental**

- *Talk*: one picture and a recording, or a few typed sentences, and the person speaks
- *Night List*: paste many prompts or a table, press *Start the list*, and find a clip for each in the morning
- *Camera Move*: choose a picture and a move, such as push in, orbit or crane
- *Change Shape*: a finished clip becomes tall, square or wide, and MAGI-2 paints what is missing around it
- *Scenes*: `stills_first` shows still pictures of every scene before it makes the film
- *Continue Clip*: `where` *before* makes the seconds before your clip
- *Prompt*: a timeline for what happens, what is said and what the camera does, second by second
- *Refiner*: 2560×1440 and 3840×2160, in parts if the RAM is small
- *Load Model* reads twelve more public MAGI-2 files, such as W3A8, NVFP4, INT8 and the original in 16 bits. Also Alissonerdx's LatentFlow. *EntroPack Mix* puts together weights in the size you want
- *Text Encode* reads Qwen3.5-27B as BF16, FP8, AWQ, GPTQ or GGUF, or takes it from ComfyUI's *Load CLIP*
- *Save Clip*: `while_decoding` writes the video while it is decoded, `encoder` can use the graphics card's own
- *Attention*: FlashAttention, SageAttention 2 and 3, and Kitchen

**Better**

- *Small Steps*: with `light` 1 after the first step and 0.3 later, a clip has nearly the light of one made at full size. The examples are set that way, your saved workflows stay as they are
- *Decode*: where one shot changes to the next, you rarely see both on top of each other any more (`clean_cuts`, on in new nodes and all examples)
- The main workflow has a new example: four neighbours and their summer games, 30 seconds in one go
- While a clip runs, a line shows what each step waits for: the SSD, copying or the card
- Pictures, videos and sounds that you use again are not encoded again, also after a restart. Unused ones go after 7 days; `keep` in *Text Encode* switches it off
- The first step starts sooner. Another LoRA, size or length no longer reads the weights in RAM again
- *Decode*: `tile_size` for a card that is nearly full
- LoRAs from ComfyUI's *Load LoRA* and rgthree's *Power Lora Loader* work with *KSampler*. Before, they changed nothing
- *Load LoRA*: `start_percent` and `end_percent` limit a LoRA to some of the steps, whatever their number
- Prompts written for other tools work as they are, with names such as `<image_1>` or `[Image 1]`. Type `@` to choose one of your pictures
- *Save Clip* also writes a GIF, a WebP, single pictures or the sound alone, and draws subtitles into the picture
- *References* takes pictures, videos and sounds by their path
- *Load Latent* opens clips saved by Alissonerdx's nodes, and *Save Latent* writes files for them
- When something stops a clip, the message says what to do, more often with a button that does it
- When a workflow without MAGI-2 needs the RAM kept for the next clip, it gets it
- Windows: your PC stays awake while a clip or a download runs
- Clearer help in the nodes. README, FAQ and Troubleshooting start with the answer
- Linux: the installer finds a running ComfyUI wherever it lies, also with conda or uv

**Fixed**

- A rare stop with "KeyError" in the middle of a clip
- After *Stop* and *Run*: a clip that can't go on from its kept steps starts from the beginning the next time, and the finished clips of that run stay
- Grey pictures and very long, thin ones stopped the run as first frame, last frame or reference
- A long reference video filled the RAM. Now its first 30 s are used if it doesn't fit, and the node says so
- *Copy report* showed short texts that you wrote in *Scenes*, *Idea* and *Prompt*. Now they are only counted
- A full disk left half files behind. As soon as there is room again, finished steps are kept again
- Windows: a virus scanner that held a new file for a moment could cost you a clip or a download
- *Decode* stopped with an error although the clip was finished, when Windows still used the safety copy
- Downloads begin again less often, and two ComfyUIs no longer download the same file at the same time
- *Join Clips*: a frame that you cut off could flash up when the clips have different frame rates
- With several workflows open, the page no longer works in the background for those you don't see

## 2.8.9

**Better**

- RTX 50: the last step, turning the finished clip into pictures, takes 3 s instead of 7 s from the second clip on (*Decode*, 5 seconds at 1280×720, RTX 5090). The picture is nearly the same. All examples use it; your saved workflows keep the old way until you press *Make it faster* in *Decode*
- The notes and titles of the examples, the time line and the hints in empty boxes appear in your language
- Shorter notes in the examples
- *Several Prompts*: the example's note showed an outdated text
- *Idea*: the scenes of a film no longer begin with a label such as "Shot 1", which MAGI-2 could take for part of the scene
- *Idea*: small language models no longer leave numbers and headings such as "1. Style:" in the prompt
- *Skin and detail from MiniMax H3*: faces change less, because the example now has `denoise` 0.2 instead of 0.3. 5 seconds take [2 min 7 s on an RTX 4090](workflows/last-pass.md)

## 2.8.8

**Fixed**

- `mamad 0.7` could stop ComfyUI and the graphics driver, mostly in long clips. The likely cause is repaired. In addition, clips of more than 5 seconds at 12.5 fps, or larger than 1280×720, now use version 0.5 by themselves

## 2.8.7

**New**

- Buttons and messages on the page in Chinese, Japanese, Korean, French, Spanish, Portuguese, Russian, Italian and Turkish. They follow the language chosen in ComfyUI; reload the page after changing it
- [Mamad-Attn 0.7](workflows/attention.md#mamad-attn), experimental, for RTX 50: choose `mamad 0.7` in *Attention*. On an RTX 5090, for 5 seconds at 1280×720, attention takes less than half as long as full attention. Your saved workflows with `mamad` keep version 0.5 and give the same clip

**Better**

- [*Scenes*](workflows/scenes.md) and *Idea*: every scene has its own box with its own seconds. *Scenes* also shows how far each one is: finished, running, next, or will be made again
- *Image to video, from your photo*: the clip takes the shape of your picture, so an upright photo is no longer cut
- *Continue Clip* and *Scenes* in a workflow older than 2.8.3: one press, and the change from one clip to the next is much harder to see
- After an update and the restart, a page that is still open says that it has to be reloaded
- *Scenes*: after *scene again*, `run` goes back to *next scene* by itself
- *Choose Quality* on *Fast* gives a crisper picture, as in our examples. The same seed gives a slightly different clip. If *Download* appears, press it once (60 MB)
- The warning about a slow SSD also names a common cause: an NVMe slot that runs at half speed

A clip with `mamad`, `sol` or `spark` that was stopped before the update starts from the beginning.

## 2.8.6

**New**

- After the installation, one press opens the workflow for your first clip. Later it is in ComfyUI's menu under *MAGI-2*
- [A short first try](workflows/main.md#steps) of a long video: *Only shot 1* makes the first 8 seconds. *Back to 30 s* brings the rest back
- [A film from one sentence](workflows/idea.md#a-film-from-one-sentence): write your story in one sentence, and all scenes are written for you. Change what you like, then press Run once for each scene. Experimental
- When the drive with your models is full, *Load Model* offers your other drives, and one press puts the files there
- [Make more clips like the one you like](workflows/variations.md): write its seed into *Variation*, and one Run makes four with the same scene and other details, in picture and sound
- [A last pass through MiniMax H3](workflows/last-pass.md) for skin, hair and cloth, with ComfyUI's own nodes and 42 GB of further files. Experimental, not tried with a real clip yet

**Better**

- Search for *magi* in ComfyUI's *Templates*, and all our example workflows appear
- The main workflow, the examples at 1280×720 and 720×1280 in 8 steps, and *Choose Quality* on *Fast* keep straight lines clean, such as window bars: our upscaler v2 makes the last enlargement. Press *Download* once (224 MB). Your saved workflows stay as they are; only *Fast* gives a slightly different clip with the same seed
- *Small Steps* has a new setting, `detail`: more or less fine detail after the last enlargement. The examples use 0.3, which looks closest to a clip made entirely at full size
- When the memory is too small for a clip, two buttons set what fits: a shorter clip or a smaller picture
- When a clip fails, one sentence says why, and *Show me* leads to the place
- The time estimate is shorter when your prompt was already prepared in an earlier Run, also after a restart
- *Idea*: a prompt that you changed stays when you change a setting. A new idea or the button writes a new one
- A setting made for another PC or another clip no longer stops the Run: your clip is made, and the report says what was used instead
- *Small Steps* says when its size doesn't suit the chosen upscaler and the clip comes out less clean
- When an upscaler is too large for your graphics card, our small one takes over if you have it. That is faster than the way through pixels, and the clip looks a little different than before

## 2.8.5

**New**

- [Several values of a setting](workflows/try-values.md): one Run makes a clip for each value and shows them side by side, with the value above each. *Try Values*
- [Put clips together](workflows/join.md): two clips, or a whole folder, become one film, with hard cuts or soft ones. Works without a graphics card. *Join Clips*
- When a clip stops with an error, the node says why, often with a button that repairs it: another size, the missing *Load VAE*, *Decode it again*
- [Several short scenes made as one clip](workflows/scenes.md): in *Scenes*, set `together` to 10. Scenes of up to 10 seconds in all are then made at once, as far as it fits your PC
- *Compare Clips*: choose how many clips stand in one row
- [What to take for your PC](your-pc.md#what-to-take), from 8 to 32 GB of graphics memory, and [answers to common questions](faq.md)
- [A second upscaler to choose](workflows/small-steps.md#which-upscaler) in *Small Steps*, v2: cleaner edges, a softer picture. v1 stays the default

**Better**

- Example workflows open without ComfyUI's download window, which left out MAGI-2 itself. *Download* in *Load Model* fetches everything
- *Choose Quality* on *Fast* makes a 5 s clip at 1280×720 about 5 s sooner. The same seed gives a slightly different clip. Press *Download* once (60 MB)
- A new Run closes the old error messages

**Fixed**

- The line with your settings below a clip looks the same on every PC

## 2.8.4

**New**

- [Go on from a finished clip](workflows/continue.md) with one button below it: make it longer, change some seconds, or improve it
- [Put yourself or friends into a clip](workflows/main.md#your-own-people): choose a photo in the main workflow, then press *Use the picture* below the prompt
- [Twelve example clips](../samples/README.md), each with its prompt, its settings and the time it took. Download the workflow and make your own version
- [Show how a clip was made](workflows/save.md): a line below the picture names size, steps, graphics card and time. One button copies it as text for Discord
- [Change a part of a clip](workflows/change-seconds.md): drag two handles below the video to choose the seconds
- [Improve only one place in the picture](workflows/improve.md): stop the video there and paint over it
- Choose a shape such as 9:16 and a size such as 720p from two menus, or take the shape of your photo. *Empty Latent*
- A clip of exactly as many frames as you need. *Empty Latent*, `frames`
- Keep a clip before it becomes a video, and make the video later without computing the clip again. *Save Latent*, *Load Latent*
- Making a clip longer, improving it, and using photos of people: each is now [a single block](workflows/text-to-video.md#as-one-block) for your own workflows

**Better**

- Example workflows open large enough to read. In the main workflow, the prompt, the download button and the finished video stand side by side
- When your prompt describes a longer or shorter clip than you set, *Empty Latent* says so and corrects it with one press
- [Smoother movement](workflows/refiner.md) without a larger picture: *Refiner*, `size` *same size*, doubles the frames. Experimental
- Films with many attempts per scene start without a wait. *Scenes*
- Error messages say what is wrong and what to press. [More help for each](troubleshooting.md)

**Fixed**

- Nodes became taller each time you opened a workflow or undid a change. Now they keep their size
- Loud moments in the sound no longer crackle
- The button *Test full size* in *Time Estimate* showed an error. Now it shows how long a step takes
- Places you painted over in *Improve Clip* kept a part of the old picture. Now they are made completely new

## 2.8.3

**Start here**

- [*The main workflow*](workflows/main.md): up to 30 seconds in one go, 8 steps, with up to four pictures of your people

**New: edit and finish clips, also from other programs**

- [*Change Seconds*](workflows/change-seconds.md): make a part of a clip again with other words; the rest stays. Experimental
- [*Improve Clip*](workflows/improve.md): cleaner detail, a larger size, or only a painted area changed. Experimental
- [*Bridge*](workflows/bridge.md): the seconds between two clips, or a loop. Experimental
- [*Compare Clips*](workflows/compare.md): several clips in one video, with their names
- [*New Sound*](workflows/new-sound.md): speech and noises for any video. Experimental
- [*Save Clip*](workflows/save.md): H.264, H.265 or ProRes in the quality you choose, or the best that fits Discord
- *Decode*: more treble for a [dull sound](faq.md#the-sound-is-dull-what-can-i-do), and even loudness
- *Encode Clip*: the [refiner](workflows/refiner.md) for a video from any program

**New: easier to begin**

- [*Choose Quality*](workflows/text-to-video.md#fast-good-or-best): Fast, Good or Best, with the time on your PC behind each
- [*Idea*](workflows/idea.md): one sentence becomes a long prompt, on your own PC. Experimental
- [*Prompt*](prompts.md): menus for shot, camera, light, look and sound, and twelve examples
- MAGI-2 as [one block](workflows/text-to-video.md#as-one-block): Text to Video, Picture to Video and Refine, for your own workflows. *Nodes* > *Comfy Blueprints* > *MAGI-2 Home*
- [Without a card of your own](without-a-card.md): a notebook for Google Colab, one line for rented machines
- [A rough 3D scene becomes a film](workflows/rough-scene.md): your cuts and camera, your people. Experimental

**Better**

- A list of prompts overnight: [from the command line](workflows/make-clip.md)
- *Scenes*: [`together`](workflows/scenes.md) makes neighbouring scenes in one pass, without a join. Experimental
- [Several prompts](workflows/several-clips.md): *Add prompt* makes a new box. Paste a whole list, or drop a text file, and every prompt gets a box of its own
- Stop [one clip of several](workflows/several-clips.md); the others go on
- The browser tab shows the time left. A tone or a notification, if you like: [FAQ](faq.md#can-i-do-something-else-while-it-runs)
- The same prompt is not encoded again after a restart
- Help texts on the nodes in Chinese, Japanese, Korean, French, Spanish, Portuguese, Russian, Italian and Turkish, and clearer ones in English

**Fixed**

- *Continue Clip* and *Scenes*: the join is much harder to see. The moving pattern after it is weaker, and fine detail stays nearly the same. In a workflow from an older version, set `memory_until` to 0.5 and `match_detail` to 1
- *Continue Clip*: `memory_seconds` 0 is really without memory
- *Continue Clip*, *Bridge* and *Scenes*: a LoRA or *Attention* that starts at a later step starts at the right one

## 2.8.2

**New**

- *Load Model* says when a new version of these nodes is out, shows what it brings and installs it with one click. ComfyUI's settings can switch it off. [How to update](faq.md#how-do-i-update)
- *Refiner* and *Small Steps* download their own files: press *Download* in the node. [Refiner](workflows/refiner.md)
- *Small Steps* enlarges with a network of ours, *picture upscaler (mamad8)*: a little sharper than pixels, in about the same time. It comes with the nodes. Saved workflows keep pixels
- *Small Steps*: `upscaler` also offers LBH's network trained further by us. It takes 0.1 s, and people who move keep cleaner edges than with LBH's

**Better**

- [Just tell me what to use](workflows.md#just-tell-me-what-to-use): four rows, from an idea to 1280×720
- The *Scenes* and *Continue Clip* examples show in three numbered parts what to do
- New in the docs: [clips larger than 1280×720](workflows/720p.md#larger-than-1280720), and what helps against [dull sound](faq.md#the-sound-is-dull-what-can-i-do)

## 2.8.1

**Better**

- *Continue Clip* and *Scenes*: brightness and contrast climb less in the new part. `memory_noise` sets how much is done against it
- The plain 8-step examples keep the scene of the 16 steps: the LoRA works from step 5 on. [8 steps](workflows/lora-8-steps.md)
- *Refiner* on small cards: 5 seconds in 54 s instead of 185 s with 7.2 GB of the card. [Refiner](workflows/refiner.md)
- EntroPack weights unpack faster on the card and need 220 MB less of its memory

**Fixed**

- *Scenes*: the sound no longer stops for a moment between two scenes, and every scene has exactly the length you asked for. [Several scenes](workflows/scenes.md)
- The *KSampler* example follows the frame rate of the clip and no longer stands still at the end
- *Time Estimate* counts LoRAs that change only the sound

## 2.8.0

**New**

- *Refiner* makes a finished clip larger and smoother: 1920×1088 at 25 fps from 896×512. [Refiner](workflows/refiner.md)
- *Continue Clip* makes a clip longer and keeps its movement, light and voice. Experimental: fine detail still gets a little sharper after the join. [Continue a clip](workflows/continue.md)
- *Scenes* makes several scenes in a row: look at each one, repeat it or go on, and get one clip. Experimental: fine textures come out a little sharper from scene to scene. [Several scenes](workflows/scenes.md)
- After a cancel, a crash or a restart, the next *Run* with the same settings and seed goes on after the last finished step. `resume` in *Load Model* switches it off
- *Prompt* writes the prompt from single fields, or from an answer of ChatGPT. [Prompts](prompts.md)
- Installer: finds ComfyUI, installs or updates the nodes and downloads the weights that fit. On Windows double-click `install_windows.bat`, on Linux run `python3 installer.py`
- *Load Model* downloads missing files itself, proposes the best weights for your SSD and goes on after an interruption. Without a browser: `download.py`. [Download](weights.md#download)
- Before *Run*, every sampler says whether all files are there, whether the clip fits and how long it takes
- Alissonerdx's EntroPack weights run: 1.7 to 3.4 bits, 114 to 213 GB. mesmertech's INT4 ConvRot loads too, 245 GB, experimental. [Which weights?](weights.md)
- New example workflows, among them 1280×720 in 8 steps, a picture that speaks your sound, a given voice, tall clips and four clips to choose from. The list of templates says what each one does. [All workflows](workflows.md)
- `fps` takes any number, and `seconds` at 0 makes one still picture
- *References* takes all pictures, videos and sounds in one node
- `keep_ram` off in *Load Model* gives the RAM back after every clip. ComfyUI's *Unload Models* does it too

**Better**

- The workflows with Alissonerdx's LoRA make 8 steps instead of 6, at strength 0.8, for better movement and detail. `lora_6_steps` in their names is now `lora_8_steps`
- Less is read from the SSD: what lies on the card stays there for the next clip and while *Small Steps* changes the size, and the RAM is shared better
- The same weights on several SSDs are read from all of them: `python engine/replicas.py FILE COPY`
- Shorter steps with many references: `detail` leaves out what looks alike
- Clips that are computed in pieces copy less and need less card memory
- *Time Estimate* knows more cards and is closer for the first clip
- Clearer tooltips and messages, with a button that repairs what is missing
- Samples also pass through the *Refiner* of MAGI-2-ComfyUI. [With other MAGI-2 nodes](workflows/other-packs.md)
- Wider ranges for typed values. `ram_gb` is used as you typed it; more than the PC has stops with a message
- Mamad-Attn also runs on small clips
- Shorter, clearer docs and website

**Fixed**

- Saved clips no longer hold the path of your model file
- Unfinished downloads of Alissonerdx's files are always noticed
- After a run that was stopped while the text was encoded, `keep_ram` off gives the RAM back too
- `piece_tokens` set by hand reserved too much card memory for a short clip

## 2.7.0

**New**

- *Small Steps*: `upscaler` enlarges the clip directly in the latents with [LBH's small network](https://huggingface.co/LBH-123-AI/Wan-latent-Resizer) (102 MB), in 0.1 s instead of 6 s for 5 s of video. It blurs the borders of people who move, so pixels stays the default
- *Load LoRA*: `sound_strength` gives the sound another strength than the picture. `skip_layers` can also weaken single layers, such as `38:0.5`, and `auto` leaves out the layers that are known to do harm. [Settings](reference/settings.md#magi-2-home-load-lora)

**Fixed**

- *Small Steps*: some sizes, such as 992 wide with scale 0.75, stopped the run
- *Small Steps* with Alissonerdx's QTIP files: the clip could start again from the first step after the change of size, mostly on cards with much memory

## 2.6.0

**New**

- *Load Model* finds your weights by itself: `model` on auto takes our file, otherwise the smallest one from Alissonerdx. All example workflows use it, so they run with either
- Alissonerdx's QTIP Mix with 1.5 and 2 bits, 113 GB, runs. [Which weights?](weights.md)
- *Copy for Discord* under the report: settings and times of your clip as short text, without file names. Nothing is posted; the prompt is added only if you tick the box. Not yet for *Run Together*
- The note in every example workflow says which version of these nodes it needs, and what is new
- The nodes show the few settings that everybody needs. *More settings* shows all the others, also in ComfyUI's classic look. One that you changed stays visible, and old workflows keep their values
- The example workflows have pictures under *Templates*, and *Text to video, start here* comes first
- `magi2_home_t2v` says what to change first, and can be used as a simple form: at the top left, change from *Graph* to *App*

**Changed**

- Mamad-Attn 0.5 computes the first frames exactly. With 0.4, they could get small pale spots. Clips with it come out slightly different than in 2.5.0

**Better**

- ComfyUI starts faster if you have many model folders or a network drive, and our nodes no longer wait for an unreachable drive
- More than 140 GB of RAM are used if the clip needs them, for example with `min_bits` 4. A number typed into `ram_gb` is no longer cut
- *Attention* and *Load Model* say which number means automatic, and *Attention* offers only the inputs that the chosen method uses
- If a file is missing, the message also says how large it is
- `card_check.py` and `windows_check.py` no longer report faults that are none
- More answers in the [FAQ](faq.md)

**Fixed**

- Your own sound in `guide_audio` comes back unchanged. Until now, it went through the model's encoder and decoder, which changed voices and music a little. [Your sound](workflows/your-sound.md)

## 2.5.0

**New**

- *Load LoRA*: `first_step` and `last_step` set the steps in which a LoRA works. [Settings](reference/settings.md#magi-2-home-load-lora)

## 2.4.1

**Fixed**

- Clips computed in pieces: after a few steps, Mamad-Attn gave up although the card had room. Full attention took over, which is slower
- [30 seconds at 1280×720](workflows/30-seconds.md) now takes 10 min 39 s instead of 13 min 53 s on an RTX 5090
- The expected time in the log and in *Time Estimate* with *Small Steps*
- Two outdated tests

## 2.4.0

**New**

- [30 seconds at 1280×720](workflows/30-seconds.md) in one go: an example workflow with 8 steps
- *Small Steps*: makes the first steps at a smaller size, then enlarges the clip and finishes it at its own. Connect it twice for two sizes. Experimental

**Changed**

- Mamad-Attn 0.4 compares fewer pairs in long clips, from 190,000 picture tokens on, such as 30 seconds at 960×544. They are faster and come out different than in 2.3.3. Shorter clips stay the same

**Better**

- Mamad-Attn also works in clips that are computed in pieces, such as long ones. Until now they got full attention

## 2.3.3

**New**

- Every prompt gets its clip, whatever `batch_size` says. With another sampler than *euler*, or `cfg` above 1, several clips now run too, one after the other
- *Run Together*: every clip can have its own LoRAs. A *Generation* with several prompts, or a `batch_size` above 1, counts as several. Clips with another model file run after the others

**Changed**

- With a LoRA, the same seed no longer gives exactly the same clip as in 2.3.2

**Better**

- Faster steps with a LoRA: it adds about a third of the time that it did, 0.37 instead of 1.10 s per step for 5 seconds at 1280×720 on an RTX 5090

**Fixed**

- Several clips with different memory settings now run, with the settings of the first
- A sound latent that is longer or shorter than the video now works
- Prompts encoded by other nodes now work if their size fits
- `bits` with one entry per step now works with samplers that run the model several times per step
- `tau_noise` was wrong if `video_shift` was not 7
- If `card_gb` makes several clips run one after the other, the report says so

## 2.3.2

**New**

- Mamad-Attn works with references and several clips at once. With `cfg` above 1, it runs, but we have not tested it
- *Attention* sets itself: pick `method`, and the rest is automatic. Numbers you type win, and the report shows what was used
- The nodes run what you choose. If something runs differently, a line with CHANGED at the top of the report says what and why

**Changed**

- `first_step` 0 starts Mamad-Attn at step 7 of 16, no longer at step 1, so the clip stays close to the one with full attention. Clips come out differently than in 2.3.1; set `first_step` to 1 for the old start
- `tau` 0 in *Attention* now means automatic. Workflows saved with 0: 0.01 gives nearly the same. All other saved numbers stay

**Better**

- Every clip with Mamad-Attn checks the first result on your card against full attention. If it is wrong, the clip gets full attention. The report says so
- A weights file with empty parts, left by a download that broke off, is found before step 1
- Mamad-Attn 0.3.1: faster, same clips with the same `first_step`
- *Time Estimate* counts Mamad-Attn
- `at_once` in *Run Together*: the number you type is tried, even if our calculation finds no room for it. If the card's memory runs out, fewer clips are computed at once
- `image_scale` and `video_scale` above 1 now enlarge references. We have not tested this yet
- Sounds with more than two channels are mixed down to stereo, no longer refused

**Fixed**

- Clips with cheaper attention no longer change the card speed that *Time Estimate* learns
- `first_step` and `last_step` count steps, also with `cfg` above 1 and with samplers that run the model several times per step
- Mamad-Attn computed layers 0, 1, 38 and 39 wrongly if you took them out of `full_layers`. They always keep full attention now

## 2.3.1

**Better**

- Mamad-Attn has kernels for RTX 30 and 40. We tested them on an RTX 5090, not yet on these cards
- The report names the version of Mamad-Attn, and says when full attention is faster at this size

## 2.3.0

**New**

- Experimental: Mamad-Attn, our own cheaper attention, `mamad` as `method` in *Attention*. [Mamad-Attn](workflows/attention.md#mamad-attn)

**Changed**

- `first_step` in *Attention* is 0, automatic: step 1 for `mamad`, step 7 of 16 for Spark and Sol, and earlier in shorter runs. Saved workflows keep their number
- With `last_frame`, the clip ends one frame before your picture. As the last frame, the picture itself could flicker

**Fixed**

- If the card fills up during a clip, `ram_gb` set by hand stays the limit

## 2.2.0

**New**

- The nodes choose the fastest way that fits your card, RAM, size and length. A clip that does not fit on the card is computed in pieces, and its data can wait in RAM. The steps give the same result, bit for bit. [Your memory](your-pc.md#how-the-nodes-use-your-memory)
- If the card fills up during a clip, only the current step is repeated
- `piece_tokens`, `waiting_tokens` and `trunk_from_ssd` in *Load Model*, to decide it yourself
- Experimental: `last_frame` in *Empty Latent* ends the clip on your picture. Workflow: `magi2_home_first_last_frame_lora_6_steps`. [The last picture](workflows/first-picture.md#the-last-picture)
- Experimental: *Attention*, with Spark and Sol. It saves time only when the card, not the SSD, sets the pace. Workflow: `magi2_home_attention`. [Cheaper attention](workflows/attention.md)
- Experimental: a workflow for up to 8 reference pictures, several prompts in one run and 6 steps, `magi2_home_references_lora_prompts`

**Better**

- A clip is finished about 11 s sooner, on our RTX 5090 with 32 GB of RAM: prompts and reference pictures are read 8 to 10 s faster, and step 1 starts 18 instead of 30 s after Run. The clip stays the same, bit for bit
- *Decode* needs no more card memory for long clips than for short ones. On a small or full card, it decodes the picture in overlapping parts, which changes it a little
- If decoding fails, the clip is saved, and *Load Latent* opens it
- A missing VAE or sound decoder stops the run before step 1, not after the last
- *Time Estimate* reads the size and length of your references from their files, and counts them when a *Reference* node in the chain is switched off

**Fixed**

- With a 32 GB card and little free RAM, a longer clip after a short one could stop with "The size of tensor a (0) must match"

## 2.1.2

**Fixed**

- Large reference pictures no longer fill the card: each one is shown to the text encoder at about 1 megapixel at most. Clips with larger pictures come out slightly different from 2.1.1
- When a node of ComfyUI, such as *KSampler*, stops with an error of this pack, the message appears on the page again

**Better**

- *Time Estimate* counts every picture of a batch, the size of the LoRAs, `min_bits` and `longest_side`, reads the text encoder once for several prompts, and says which size it assumes when no latent is connected
- Clear messages for a missing LoRA file, and for *Load Video*, *Load Image* or *Load Audio* without a file
- The preview takes less processor time

**Changed**

- The workflow for 6 steps leaves out layers 0 and 1 of Alissonerdx's LoRA, no longer 38 and 39: `skip_layers` is `0,1`

## 2.1.1

**Fixed**

- Several clips in one run with a LoRA stopped with an error before the first step, from several prompts and from several seeds
- With `min_bits` set by hand, several clips in one run were planned with a wrong amount of RAM

## 2.1.0

**New**

- RTX 30 and 40 cards, and workstation cards of these generations
- *MAGI-2 Home Sampler* and *Sampler (Advanced)*, with the settings and samplers of ComfyUI's *KSampler*
- Several clips in one run, from several prompts or seeds
- Clips with different settings in one run: size, length, steps, seed, sampler
- Alissonerdx's 4-bit and QTIP weights
- Reference pictures, videos and sounds
- A video for your own sound
- LoRA, without converting the weights. `skip_layers` leaves chosen layers unchanged
- *Time Estimate*
- A moving preview of the clip in the sampler
- When a node fails, a block for your report in ComfyUI's window
- A report of everything that is chosen automatically
- Messages appear on the page, with what to do
- One weights file instead of four
- Nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit

**Better**

- 1 GB of the card stays free during a clip (`keep_free_gb`)
- With little RAM, the first clip starts sooner: the prompt is encoded before the RAM is reserved
- The RAM limit of containers is respected, and the start is faster where their processors are limited
- Faster attention on RTX 50 cards
- No compiler and no Triton needed

**Changed**

- `bits` at `auto` no longer depends on the PC, so a seed repeats its clip on the same kind of card. For the old behaviour, enter `rise`

**Coming from version 1**

The pack has a new name: it was ComfyUI-MAGI2-Home. Delete its old folder in `custom_nodes`, install the pack as in the [README](../README.md#your-first-clip) and restart ComfyUI. The weight files stay where they are. Saved workflows keep working; their sampler is now called *MAGI-2 Home Sampler (old)*. The four older weight files work too: choose the 1-bit file as `model`.

## 1

Text to video and a first picture, on RTX 50 cards.
