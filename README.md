# LoRA Forge — Unsloth LoRA/QLoRA Training Environment

A LoRA/QLoRA fine-tuning environment built on the official
[Unsloth](https://github.com/unslothai/unsloth) Docker image, targeting the
RTX 5090 (Blackwell, sm_120). Target models: Gemma 4 12B, the Qwen3.5 / 3.6 /
3.8 family, and Qwen4 35B-A3B (MoE). Ships with the **LoRA Forge WebUI** for creating, cancelling,
resuming, and monitoring training jobs from the browser, including one-click
reuse of past training configurations and updating Unsloth through A/B slots
without rebuilding the image.

## Directory layout

```
llm_lora_train/
├── Dockerfile             # Official unsloth/unsloth image (pinned by digest) + LoRA Forge deps
├── docker-compose.yml     # GPU (Docker native CDI), ports, volumes
├── .env.example           # Environment variable template (copy to .env)
├── DESIGN.md              # WebUI design system (Linear-style dark theme)
├── patches/               # Managed patches applied to Unsloth A/B slots (see below)
├── webui/                 # LoRA Forge FastAPI backend + vanilla JS frontend
├── tests/                 # pytest suite (mounted read-only in the container)
├── webui-data/            # WebUI jobs, logs, private HF token (created at runtime, not in VCS)
└── work/                  # Mounted at /workspace/work
    ├── webui_runner.py    # Generic Unsloth training runner used by the WebUI
    ├── rationalize_think.py       # Reasoning distillation (推理補完, see below)
    ├── prepare_blind_captions.py  # Scene → A1111 tag dataset (unfinished, see below)
    ├── patches/           # Unsloth compiled-cache auto-repair (see below)
    └── check_env.py       # Environment health-check script
```

## Prerequisites

- NVIDIA driver and [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html) ≥ 1.19,
  with the CDI spec `/etc/cdi/nvidia.yaml` generated (usually kept up to date by
  `nvidia-cdi-refresh.service`; otherwise run
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`)
- Docker ≥ 28 (compose mounts the GPU via Docker native CDI)
- Add yourself to the docker group (one-time):

```bash
sudo usermod -aG docker $USER
newgrp docker   # or log out and back in
```

## Usage

```bash
cp .env.example .env       # fill in HF_TOKEN (required for gated models such as Gemma)

docker compose build       # first build (pulls the official image; large, takes a while)
docker compose up -d       # start
docker compose exec unsloth python /workspace/work/check_env.py   # health check

docker compose exec unsloth bash   # shell into the container
```

Service endpoints:

| Service | Location |
|---|---|
| LoRA Forge WebUI | http://localhost:6003 |
| JupyterLab | http://localhost:6001 (password = `JUPYTER_PASSWORD` in `.env`) |
| Unsloth Studio (optional) | http://localhost:6002 |
| SSH | port 6022 |

> **Security**: the WebUI has no authentication, and the compose port bindings
> listen on all interfaces. If the machine is not on a trusted network, change
> `"6003:8080"` in `docker-compose.yml` to `"127.0.0.1:6003:8080"` and access
> it through an SSH port forward. Do not expose it directly to the internet
> without authentication and TLS.

## LoRA Forge WebUI

Open <http://localhost:6003>. Main features:

- Four ready-made presets: FineTome, Complete FABLE, Gemma 4, and Qwen4 MoE
  (attention-only LoRA, one full epoch at 16k context; keeps the dataset you
  already picked).
- **Load past configurations**: pick a historical job from the list and fill
  the form with its full training parameters in one click (HF token excluded).
- Configure model, data format, LoRA rank/alpha, context length, batch size,
  and training schedule.
- Only one GPU training job runs at a time; background training, live logs,
  cancellation, and checkpoint resume.
- Scans `work/outputs` for completed PEFT adapters.
- **Unsloth A/B slots** (Unsloth 版本 page): update unsloth + unsloth_zoo to the
  latest upstream without rebuilding the image. The new pair is built and tested
  in the unused slot and goes live only if it passes; one click rolls back. See
  [Unsloth A/B slots](#unsloth-ab-slots-update-without-rebuilding).
- **Reasoning distillation** (推理補完 page): let the base model add `<think>`
  reasoning to chat datasets that have none. See
  [Reasoning distillation](#reasoning-distillation-推理補完).
- The HF token is written only to `webui-data/hf_token`, never into job JSON
  or logs.

Tests:

```bash
docker compose run --rm --no-deps --entrypoint /opt/venv/bin/pytest webui -q /workspace/tests
node --check webui/static/app.js
```

## Training Qwen4 35B-A3B (MoE)

1. Put the safetensors weights under `work/models/<name>/` (a GGUF cannot be
   trained) and free the GPU, e.g. unload any Ollama model.
2. Pick the dataset. For a 推理補完 dataset, press "用它建立訓練".
3. Apply the **Qwen4 MoE** preset. It keeps the dataset path and format, but sets
   max samples to 0 (all) and masks empty `<think>` blocks. Change the model path
   if yours differs; the default lives in `webui/static/app.js`.

The preset trains attention only: `q_proj,k_proj,v_proj,o_proj` for the full
attention layers and `in_proj_qkv,in_proj_z,out_proj` for the linear attention
layers (30 of 40). Leave out `gate_proj,up_proj,down_proj`: Unsloth would add a
separate LoRA for each of the 256 experts per layer, about 930M parameters at r16
versus 14M for attention only, which does not fit next to the model in 32 GB.

With 4-bit loading, Unsloth quantizes only the routed experts and keeps attention
in 16 bit. On an RTX 5090, samples of about 2k tokens run at roughly 3.7 s per
step (batch 1 × 8), using about 29 GB. The first step takes about two minutes to
compile.

Things to know:

- **移除過長 trace only applies to the FABLE format.** In other formats, samples
  longer than the context are cut at the end, which is where a distilled answer
  sits. Choose a context that fits the longest sample.
- **Reasoning effort is not passed to the chat template**, so Qwen4 training text
  always says `high`, even if the reasoning was generated at `low` or `xhigh`.
- When the model ships a `tokenizer-compat/` directory, the runner uses it for the
  tokenizer and chat template.

## GPU access: Docker native CDI

The compose file uses Docker native CDI (`driver: cdi` + `nvidia.com/gpu=all`)
instead of `gpus: all`. Rationale: the legacy nvidia runtime hook edits device
permissions outside of cgroups, so any `systemctl daemon-reload` on the host
can revoke GPU access from long-running containers (symptom: training suddenly
fails with `Can't initialize NVML`). CDI writes device permissions into the OCI
spec where systemd can see them, fixing this for good. The setting is scoped to
this project only — it does not touch the global mode in
`/etc/nvidia-container-runtime/config.toml` and does not affect other
containers on the machine that use `gpus: all`.

## work/patches — Unsloth compiled-cache auto-repair

unsloth_zoo decompiles transformers modules with `inspect.getsource` to
generate `work/unsloth_compiled_cache/`. The `@force_accelerate_hooks`
decorator in transformers 5.14 lacks `functools.wraps`, so the generated code
for Qwen3.5/3.6 (the GatedDeltaNet layer) crashes with
`NameError: name 'args' is not defined`.

`webui_runner.py` runs a two-layer guard at every training start:

1. `patches/sanitize_unsloth_cache.py`: scans the existing cache and repairs
   broken forward stubs (unfixable files are deleted so unsloth regenerates
   them).
2. Restores the decorated forwards of the transformers module actually in use
   (looked up via `AutoConfig.model_type`), preventing broken caches from
   being regenerated after upgrades.

No manual steps are needed after upgrading unsloth / unsloth_zoo /
transformers. If the training log stops showing the「Unsloth 快取修補」line
after an upgrade, upstream has fixed the bug and this patch can be removed.
See [work/patches/README.md](work/patches/README.md) for details.

## Base image

The training stack (unsloth, unsloth_zoo, transformers, trl, torch) is the one
shipped inside the official `unsloth/unsloth` image, pinned **by digest** in the
`Dockerfile` (`ARG UNSLOTH_IMAGE`). `docker compose build` therefore never
changes the environment silently; to move to a newer image, pick a digest
(`docker buildx imagetools inspect unsloth/unsloth:<tag>` or the tag list on
Docker Hub), update the ARG, rebuild, and re-run a 100-step smoke job. The
build prints the resolved `python | torch | transformers | trl | unsloth | …`
versions right after the base image is loaded.

Two packages are upgraded on top of the image: `transformers==5.27.1` (the image
ships 5.18.0, but Qwen4's `qwen4_moe` needs 5.26+) and `datasets==5.2.0` (needed
for the matching `huggingface-hub` 2.x). Drop both pins once the base image ships
transformers 5.26 or newer.

Nightly images since 2026-09 keep the venv at `/opt/unsloth-venv`; the
Dockerfile symlinks it to `/opt/venv`, so `docker-compose.yml`, this README and
old job records can keep using `/opt/venv/bin/python`.

## Unsloth A/B slots: update without rebuilding

The image's own unsloth / unsloth_zoo are the baseline ("映像檔內建"). The
WebUI's **Unsloth 版本** page can put a newer pair on top of it without touching
the image:

- **更新至最新版** fetches the latest `main` of
  [unslothai/unsloth](https://github.com/unslothai/unsloth) and
  [unslothai/unsloth-zoo](https://github.com/unslothai/unsloth-zoo), always as a
  pair, and builds them into whichever of slot **A** / **B** is not in use:
  checkout, apply the managed patches in [patches/](patches/README.md), compile,
  then `import unsloth` in a fresh process. Only if all of that passes does the
  slot become active. A failure at any step leaves the active version as it was.
- Training jobs started afterwards get the active slot through `PYTHONPATH`
  (and their own compile cache under `work/unsloth_compiled_cache/slot-<A|B>/`).
  Each job records which slot and commits it ran with.
- **啟用** switches between 映像檔內建, slot A and slot B, and
  **退回上一個版本** returns to whatever was active before. Switching is refused
  while a training job is queued or running.
- torch, transformers, trl and the rest still come from the image. When a new
  unsloth needs newer versions of those, the import test rejects the update;
  that is the point to bump the image digest instead.

Slots, the git caches they are built from and the state file live in
`webui-data/` (`unsloth_slots/`, `unsloth_sources/`, `unsloth_version.json`).
The first update clones both repositories (about 750 MB of git history), so it
needs GitHub access from the container and takes a few minutes; later updates
only fetch what is new. Jupyter and Unsloth Studio in the `unsloth`
container always use the image's built-in version.

## Reasoning distillation (推理補完)

Chat datasets that ship only `role`/`content` (no reasoning) teach a thinking
model to skip its `<think>` phase. The **推理補完** view fixes that: it runs
`work/rationalize_think.py` against an Ollama server on the host, letting the
base model think and reply itself under the dataset's own system prompt and
history, and stores the reasoning as `reasoning_content` on the last assistant
turn. Qwen's chat template renders it as a real `<think>` block, so the LoRA
learns to reason in-domain instead of learning to stop.

- Generation is resumable: submitting the same output name again skips finished
  samples. Output lives in `work/datasets/<name>/` (`generated.jsonl`,
  `train.jsonl`, `meta.json`, `build_stats.json`).
- **思考強度** (`--think-level`) picks the reasoning effort: `default` only turns
  thinking on and lets the chat template decide (Qwen4 uses `high`), while
  `low` / `high` / `xhigh` request a level explicitly. The levels follow Qwen4;
  leave Qwen3.x on `default`. With Ollama, `xhigh` only works
  for models whose Modelfile declares `RENDERER qwen4` / `PARSER qwen4`; the job
  stops with instructions otherwise. Use a new output name when you change the
  level, because finished samples are skipped, not regenerated.
- Generation through a *local* Ollama holds the GPU, so it is mutually
  exclusive with training jobs; a remote server (RunPod etc.) is not.
  Building `train.jsonl` can run while generation is still going.
- "組出 train.jsonl" applies the length thresholds and writes the training set;
  "用它建立訓練" pre-fills the training form (messages format, empty `<think>`
  blocks masked from the loss).
- The container reaches the host's Ollama via `host.docker.internal`
  (`extra_hosts` + `APP_OLLAMA_URL` in `docker-compose.yml`); override the URL in
  the form if Ollama runs elsewhere.

### Parallel generation with llama-server

Ollama serves the `qwen35` / `qwen35moe` architectures (Qwen3.5, 3.6, 3.8) one
request at a time: `server/sched.go` blocklists them and ignores
`OLLAMA_NUM_PARALLEL` (see ollama/ollama#14510, fix pending in #17144). For
batched generation run llama.cpp's `llama-server` on the same GGUF instead and
pick **llama-server / vLLM (OpenAI-compatible /v1)** as the 推理伺服器 in the
form (`--api openai` on the CLI). The script then streams
`/v1/chat/completions` and reads `delta.reasoning_content`; llama-server needs
`--jinja` (reasoning is split by `--reasoning-format auto`, the default).

Ollama keeps the model as a plain GGUF under `$OLLAMA_MODELS/blobs/`, so no
re-download is needed. On a pod that already has the model pulled:

```bash
GGUF=/workspace/ollama/blobs/$(ls -S /workspace/ollama/blobs | head -1)   # largest blob = the Q6_K model
llama-server -m "$GGUF" --host 0.0.0.0 --port 11434 -a qwen3.8-27b-heretic \
  -ngl 99 -np 12 -c 196608 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning-format auto
```

`-np` is the number of slots (set the form's 並行請求 to the same value) and
`-c` is the total context shared by all slots (12 × 16384 here; check the
`n_ctx_seq` line in the log). The official CUDA image
`ghcr.io/ggml-org/llama.cpp:server-cuda` runs the same command with
`/app/llama-server` as its entrypoint. Q6_K weights (≈22 GB) plus a q8_0 KV
cache for 12 × 16k tokens fit a 48 GB card; a 96 GB card takes `-np 20`.

### Scene → A1111 tags (blind captions)

`work/prepare_blind_captions.py` turns
[dartags/danbooru-2408-blind-captions](https://huggingface.co/datasets/dartags/danbooru-2408-blind-captions)
(Japanese one-sentence scene summaries paired with Danbooru tags, MIT, ratings
g/s/q/e) into a messages-format `train.jsonl` for teaching the model precise
A1111 prompt tags. Targets use `summary_tags` (only tags the text supports),
tags are written A1111-style (spaces, escaped parentheses, optional leading
`nsfw`), and `--mix` shuffles in another messages dataset (e.g. the roleplay set)
so one LoRA learns both.
Train it with `empty_think: mask`; the tag samples carry no reasoning and must
not teach the model to skip thinking.

> **Unfinished**: the filter that drops posts with underage tags/words is not
> implemented yet, and `--ratings`, `--min-chars`, `--min-tags`, `--max-tags` and
> `--block-tags` are parsed but ignored. Two tests in
> `tests/test_prepare_blind_captions.py` fail for this reason. Do not build
> datasets that include q/e ratings with it until the filter is in place.

```bash
python work/prepare_blind_captions.py --shards 3 --max-samples 40000 --r18-ratio 0 \
  --mix /workspace/work/datasets/aratako-rp-think1/train.jsonl
```

## Notes

- Model caches live in a docker volume named `hf-cache`; rebuilding containers
  does not re-download models.
- `ipc: host` is required — without it, multi-worker DataLoaders fail due to
  insufficient shared memory.
- `work/unsloth_compiled_cache/`, `work/outputs/`, `webui-data/`, and `.env`
  are excluded from version control (see `.gitignore`).

## License

This project is licensed under the
[GNU Affero General Public License v3.0](LICENSE) or later. Unsloth and
unsloth_zoo are separate upstream projects under their own licenses; this
repository does not include their source.
