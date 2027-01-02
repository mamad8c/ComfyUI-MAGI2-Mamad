# Without a card of your own

Rent one for an evening. You need an RTX 30, 40 or 50, a workstation card of these generations, an A100, H100 or H200, and 170 GB of free disk. A T4 doesn't work: the nodes have no kernels for it.

## Google Colab

Experimental. A notebook with three cells installs everything and opens ComfyUI: [On Google Colab](google-colab.md). On an A100, 5 seconds at 896×512 take 3 min 54 s, the first clip 8 min 13 s.

## A rented machine

On RunPod, vast.ai or another provider, take a template with PyTorch, 170 GB of disk (310 GB for [4 bits](weights.md), 350 GB for our own file), a local NVMe SSD and driver 580 or newer, for an H100 or H200 better 595. In its terminal, in the folder with the space (`df -h` shows it):

```bash
curl -fsSLO https://raw.githubusercontent.com/mamad8c/ComfyUI-MAGI2-Mamad/main/installer.py && python3 installer.py --new --start
```

It shows card, RAM and disk, then installs ComfyUI, PyTorch and the nodes, downloads the weights and starts ComfyUI. The same line goes on after a stop, and starts ComfyUI again after a restart.

**Is the machine right?** `python3 installer.py --check` measures it in 30 seconds and installs nothing. If the SSD reads 7 GB/s or more, add `--weights w4a8` to the first line for weights with 4 bits, the best picture.

**Open ComfyUI**, from the terminal of your PC. Take the SSH command that your provider shows, and add `-L 8188:127.0.0.1:8188`:

```bash
ssh -L 8188:127.0.0.1:8188 root@ADDRESS -p PORT
```

As long as it is connected, ComfyUI is at `http://127.0.0.1:8188` in your browser.

Without SSH: add `--listen` to the first line and open port 8188 in the settings of the machine (RunPod: *Expose HTTP Ports*). The installer then prints the address. Whoever knows it can use your ComfyUI.

**Your clips:** in ComfyUI, right-click the video and save it. All of them are in `ComfyUI/output/video`:

```bash
scp -r -P PORT root@ADDRESS:PATH/ComfyUI/output/video .
```
