# Still pictures

MAGI-2 also makes pictures from text, up to 4096×4096.

![A florist with short grey hair and round glasses ties a ribbon around yellow tulips](../../samples/pictures.jpg)

*Made at 4096×4096 in 8 steps.*

| You want | Workflow |
|---|---|
| several pictures, or large ones | [Text to picture, several at once](#several-at-once) |
| one picture with the small weights, *QTIP Mix* | [One still picture](#one-picture): it takes longer, and wool and hair look cleaner |
| a picture that becomes a clip | [Pictures first, then a clip](#several-and-the-best-becomes-a-clip) |
| to change a picture | [Edit a picture](edit-picture.md) |

## Several at once

**In *Templates*:** *MAGI-2 Text to picture, several at once*, or the file `magi2_home_pictures.json`

1. Write your prompt.
2. Choose the size, and the number in *How many pictures*.
3. Press Run.

4 pictures of 2048×2048 take 135 s on an RTX 5090 with 94 GB of RAM, with the weights [*EntroPack 3.4*](../weights.md#entropack).

| To get | Change |
|---|---|
| Other pictures | `seed` in *Sampler*. The first picture gets this number, the next ones the numbers after it |
| One of them again | Its seed in *Sampler*, and 1 in *How many pictures* |
| Clearer small writing in the background | `steps` 16, and `strength_model` 0 in *Load LoRA*: 235 s instead of 135 s |
| Cleaner wool and hair at full size | A file with [4 bits](../weights.md) in *Load Model*, or *EntroPack 3.4* (213 GB). *QTIP Mix* (113 GB) makes them look slightly woven |

It needs 8 steps instead of 16 thanks to a [LoRA](lora-8-steps.md), a small file that changes the model, here at a strength of 0.4.

## One picture

**In *Templates*:** *MAGI-2 One still picture*, or the file `magi2_home_still_picture.json`

16 steps without a LoRA. In any other workflow, `seconds` at 0 in *Empty Latent* makes a picture instead of a clip.

## Several, and the best becomes a clip

**In *Templates*:** *MAGI-2 Pictures first, then a clip*, or the file `magi2_home_choose_picture.json`

1. In *Text Encode: pictures*, write what the picture shows; in *Text Encode: clip*, what happens then.
2. Press Run. The pictures appear in *Choose Picture*. The clip waits.
3. Click the best one and press Run again. It becomes the first picture of the clip.

The pictures are not made again as long as you change nothing before *Choose Picture* and ComfyUI stays open. If ComfyUI needed the RAM and dropped them, the same seed makes them again.

| To get | Change |
|---|---|
| Other pictures | `seed` in *Sampler: pictures* |
| More pictures | `batch_size` in *Empty Latent: pictures* |
| Pictures of several prompts | *Text Encode (Several Prompts)* instead of *Text Encode: pictures* |
| Another clip of the same picture | `seed` in *Sampler: clip* |
| All pictures as files | Connect *Save Image* to *Decode: pictures* |

## As a reference

A picture can also show the clip who somebody is, without being its first picture. Connect `image` of *Choose Picture* to `ref_1` of [*References*](references.md), in the place of *Load Image*.

*Choose Picture* takes pictures from any node, also from other models.

For a film with stills of every scene: [Storyboard](storyboard.md).
