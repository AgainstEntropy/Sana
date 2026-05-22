<p align="center" style="border-radius: 10px">
  <img src="https://raw.githubusercontent.com/NVlabs/Sana/refs/heads/main/asset/sana-wm-logo.png" width="70%" alt="SANA-WM Logo"/>
</p>

# 🌍 SANA-WM: Efficient Minute-Scale World Modeling with Hybrid Linear Diffusion Transformer

<div align="center">
  <a href="https://nvlabs.github.io/Sana/WM"><img src="https://img.shields.io/static/v1?label=Project&message=Github&color=blue&logo=github-pages"></a> &ensp;
  <a href="https://arxiv.org/abs/2605.15178"><img src="https://img.shields.io/static/v1?label=Arxiv&message=Sana-WM&color=red&logo=arxiv"></a> &ensp;
  <a href="https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional"><img src="https://img.shields.io/static/v1?label=HF%20Weights&message=SANA-WM&color=yellow&logo=huggingface"></a> &ensp;
</div>

<div align="center">
  <video src="https://nvlabs.github.io/Sana/WM/media/videos/hero_reel_v9.mp4#t=1" autoplay playsinline controls muted loop width="90%" onloadedmetadata="this.currentTime=1;this.playbackRate=2"></video>
</div>

## 📽️ About SANA-WM

**SANA-WM** is an efficient 2.6 B-parameter open-source world model trained natively for one-minute video generation. It synthesises 720p, minute-scale videos with precise 6-DoF camera control, paired with an LTX-2 sink-bidirectional Euler refiner for high-fidelity decoding.

Core contributions:

- **Hybrid Linear Attention** — frame-wise Gated DeltaNet combined with softmax attention every $N$-th block for memory-efficient long-context modelling.
- **Dual-Branch Camera Control** — independent main and camera branches enable precise per-frame trajectory adherence (6 DoF).
- **Two-Stage Generation Pipeline** — a long-video refiner stitched on top of Stage-1 latents improves quality and temporal consistency.
- **Robust Annotation Pipeline** — metric-scale 6-DoF camera poses extracted from public corpora yield spatiotemporally consistent action supervision.

SANA-WM completes pre-training in 15 days on 64 H100s and generates a 60s 720p clip on a single GPU; the distilled variant runs on an RTX 5090 with NVFP4 quantisation.

> **Note** This is the initial release and currently ships **bidirectional inference only**. More variants are on the way — stay tuned.

## ⚙️ Environment Setup

### Option A — conda (upstream)

```bash
bash ./environment_setup.sh sana
conda activate sana
```

This pins `torch==2.9.1+cu128`, `xformers==0.0.33.post2`, mmcv 1.7.2, Pi3X, and flash-attn. It is the canonical recipe and the one CI validates against.

### Option B — uv venv (aligned with sglang main, `torch==2.11.0+cu130`)

Use this when you want the Sana env to match an sglang checkout that pins `torch==2.11.0`, or when conda is not available on the host.

```bash
bash ./environment_setup_uv.sh                # creates ./.venv
source .venv/bin/activate
```

The script creates a project-local Python 3.11 venv via `uv`, patches `pyproject.toml` to the `torch 2.11.0+cu130 / torchvision 0.26.0 / torchaudio 2.11.0 / triton 3.6.0` stack (and drops the `xformers==0.0.33.post2` pin, which has no torch-2.11 wheel), installs mmcv 1.7.2 with `--no-build-isolation --no-cache` so it links against the env's torch ABI, and finally runs `uv pip install -e .` for the rest. It is idempotent — re-running reconciles versions and re-applies the pyproject patch.

**Caveats:**

- **No `xformers`, no `flash-attn`, no `Pi3` are installed.** SANA-WM doesn't need any of them: `xformers` is gated by `ENABLE_XFORMERS=1` (default `0`) and the entrypoint additionally sets `DISABLE_XFORMERS=1`; the `flash_attn` import in `diffusion/model/wan/attention.py` is wrapped in `try/except ModuleNotFoundError` and only reached on the Wan pipelines (SANA-WM Stage-1 uses Triton-based hybrid linear attention and Stage-2 goes through diffusers' LTX-2 modules); `Pi3X` is only loaded when `--intrinsics` is omitted, and all `asset/sana_wm/demo_*` examples ship a matching `*_intrinsics.npy`. The setup script prints copy-pasteable install lines for each add-on at the end — install only what you actually need.
- **`diffusers>=0.38.0` (pre-release deps).** The SANA-WM refiner expects `LTX2Attention.to_gate_logits`, which only landed in diffusers 0.38. The pyproject pin is bumped to `>=0.38.0` to match. diffusers 0.38 itself depends on `safetensors>=0.8.0rc0` (a pre-release) and on `huggingface-hub>=1.x`, which forces a corresponding `transformers` bump — the setup script installs the upgraded `diffusers / huggingface-hub / transformers` set together with `--prerelease allow`.
- **`setuptools<80` is hard-pinned** because mmcv 1.7.2's `setup.py` imports `pkg_resources`, which setuptools ≥80 no longer ships. If a later `uv pip install` bumps setuptools past 80, re-pin with `uv pip install "setuptools<80"`.
- **Don't mass-uninstall `nvidia-*-cu12` packages from this venv.** The cu13 nvidia wheels share the `nvidia/cu13/lib/` namespace, so if the venv ever ends up with both cu12 and cu13 stacks installed (e.g. you manually upgrade torch later), `uv pip uninstall nvidia-*-cu12` can drop shared files and leave the cu13 libs half-deleted. The cleanest fix is to nuke `.venv/` and re-run the setup script.

## 🏃 Inference

All Stage-1 / Stage-2 weights, the VAE, and the LTX-2 Gemma text encoder are
fetched on first use from
[`Efficient-Large-Model/SANA-WM_bidirectional`](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional)
— no manual download required.

### Example 1 — image + prompt + action string

```bash
python inference_video_scripts/inference_sana_wm.py \
  --image      asset/sana_wm/demo_0.png \
  --prompt     asset/sana_wm/demo_0.txt \
  --action     "w-80,jw-40,w-40,lw-60,w-100" \
  --translation_speed 0.055 \
  --rotation_speed_deg 1.2 \
  --num_frames 321 \
  --output_dir results/sana_wm_demo
```

Action DSL: each segment is `<keys>-<frames>` joined by commas. Movement keys
`w` (forward), `a` (strafe left), `s` (back), `d` (strafe right) translate
on the world horizontal plane; rotation keys `i` (pitch up), `k` (pitch
down), `j` (yaw left), `l` (yaw right) act in the camera's local frame.
`none-N` holds the pose for `N` frames.

### Example 2 — image + prompt + camera trajectory (`.npy`)

```bash
python inference_video_scripts/inference_sana_wm.py \
  --image      asset/sana_wm/demo_0.png \
  --prompt     asset/sana_wm/demo_0.txt \
  --camera     asset/sana_wm/demo_0_pose.npy \
  --intrinsics asset/sana_wm/demo_0_intrinsics.npy \
  --num_frames 321 \
  --output_dir results/sana_wm_demo
```

`--camera` is a NumPy `.npy` of shape `(F, 4, 4)` (camera-to-world
matrices); `--intrinsics` is `.npy` of shape `(3, 3)`, `(F, 3, 3)`, or
`(4,) = (fx, fy, cx, cy)` in input-image pixels. If `--intrinsics` is
omitted we estimate it from `--image` with Pi3X and abort if the
resulting FOV is outside `[25°, 120°]`.

### Lower memory

For tight VRAM budgets, opt in to lazy-load + CPU offload:

```bash
... --offload_vae --offload_refiner
```

## 🎛️ Argument Reference

| Argument | Format / Default |
|------------------------|----------------------------------------------------------------------------------------|
| `--image` | First-frame RGB image. Aspect-preserving resized + center-cropped to 704×1280. |
| `--prompt` | UTF-8 text file with the conditioning prompt. |
| `--camera` | `(F, 4, 4)` `.npy` camera-to-world matrices. Mutually exclusive with `--action`. |
| `--action` | WASD/IJKL DSL. Rolled out via `action_string_to_c2w` to a `(F+1, 4, 4)` trajectory. |
| `--translation_speed` | Per-frame translation magnitude (default `0.05`). |
| `--rotation_speed_deg` | Per-frame rotation magnitude in degrees (default `1.2`). |
| `--intrinsics` | Optional `.npy` of shape `(3, 3)`, `(F, 3, 3)`, or `(4,)`. Pi3X-estimated if omitted. |
| `--num_frames` | Total frames to generate (default `161`; the demos above use `321`). |
| `--fps` | Output mp4 frame rate (default `16`). |
| `--step` | Stage-1 DiT sampling steps (default `60`). |
| `--cfg_scale` | Classifier-free-guidance scale (default `5.0`). |
| `--flow_shift` | Override the scheduler's `inference_flow_shift`. |
| `--no_refiner` | Skip the LTX-2 refiner and decode Stage-1 latents with the Sana VAE (faster, lower quality). |
| `--refiner_root` | LTX-2 refiner root containing `transformer/` and `connectors/`. |
| `--no_action_overlay` | Skip the WASD + joystick overlay on the output video. |
| `--offload_vae` | Move the VAE to CPU between encode / decode steps. |
| `--offload_refiner` | Lazy-load the LTX-2 refiner only when needed; release afterwards. |

## 📁 HF Repository Layout

`Efficient-Large-Model/SANA-WM_bidirectional`:

| Component | Path | Size |
|------------------------------------|---------------------------------------------|-------:|
| Sana DiT (Stage 1) | `dit/sana_wm_1600m_720p.safetensors` | 10 GB |
| LTX-2 VAE (diffusers) | `vae/` | 2 GB |
| LTX-2 refiner (Stage 2) | `refiner/{transformer,connectors}/` | 38 GB |
| Gemma text encoder for the refiner | `refiner/text_encoder/` | 46 GB |
| Inference config | `config.yaml` | — |

The Sana text encoder (`gemma-2-2b-it`) is fetched separately from
`Efficient-Large-Model/gemma-2-2b-it`.

## 📝 BibTeX

```bibtex
@misc{zhu2026sanawm,
      title={SANA-WM: Efficient Minute-Scale World Modeling with Hybrid Linear Diffusion Transformer},
      author={Haoyi Zhu and Haozhe Liu and Yuyang Zhao and Tian Ye and Junsong Chen and Jincheng Yu and Tong He and Song Han and Enze Xie},
      year={2026},
      eprint={2605.15178},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.15178},
}
```
