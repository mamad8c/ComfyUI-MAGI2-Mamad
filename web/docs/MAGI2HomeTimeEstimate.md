Shows how long a clip will take on your PC, before you press Run.

Press *Measure this PC* once: it takes about 10 s, the first time longer. Before that, the estimate is a rough guess.

Put the node in front of the sampler: model, prompt and latent go through it unchanged. Without wires, it finds the sampler in the workflow by itself.

- **`model`, `positive`, `latent_image`** (wires): it reads the settings from them
- **the values in the node**: they show what another size, length, number of clips, bits, RAM, SSD or card would change. The workflow stays as it is until you press *Set in the workflow*
- **What would help?**: more RAM, a faster or second SSD, another card or other weights, each with the time of your clip. *Set the best values for this PC* writes them into the nodes, *Undo* takes them back

Outputs: the estimate as `text`, and `seconds_per_clip`: 0 if the clip does not fit.
