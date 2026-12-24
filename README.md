# LoRA Forge — Unsloth LoRA/QLoRA Training Environment

**English** | [繁體中文](README_TW.md)

LoRA Forge is a self-hosted environment for fine-tuning language models with LoRA
or QLoRA. It packages the official [Unsloth](https://github.com/unslothai/unsloth)
Docker image together with a browser UI that creates, monitors, cancels and resumes
training jobs, fills in missing reasoning in chat datasets, and updates Unsloth
without rebuilding the image.

It is developed and tested on a single RTX 5090 (32 GB, Blackwell, sm_120). Target
models are Gemma 4 12B, the Qwen3.5 / 3.6 / 3.8 family, and Qwen4 35B-A3B (MoE).

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Services and security](#services-and-security)
- [WebUI guide](#webui-guide)
- [Training settings](#training-settings)
- [Training Qwen4 35B-A3B (MoE)](#training-qwen4-35b-a3b-moe)
- [Reasoning distillation](#reasoning-distillation)
- [Unsloth A/B slots: update without rebuilding](#unsloth-ab-slots-update-without-rebuilding)
- [Command-line scripts](#command-line-scripts)
- [HTTP API](#http-api)
- [Environment internals](#environment-internals)
- [Development](#development)
- [License](#license)

## Features

| Feature | What it does |
|---|---|
| [Training jobs](#new-training) | Create LoRA / QLoRA jobs from a form, with four presets and six data formats |
| [Job history](#job-history) | Live logs, cancel, retry from the last checkpoint, reuse past settings |
| [Adapter library](#adapters) | Lists finished PEFT adapters with base model, rank, size and path |
| [Reasoning distillation](#reasoning-distillation) | Has the base model write `<think>` reasoning for chat datasets that have none |
| [Unsloth A/B slots](#unsloth-ab-slots-update-without-rebuilding) | Updates unsloth + unsloth_zoo, tests the new pair before using it, rolls back in one click |
| [Monitoring](#overview) | GPU load, VRAM, temperature, disk space and the current job |
| [Five languages](#interface-language) | Traditional Chinese, English, Japanese, Korean, Simplified Chinese |
| [Command-line scripts](#command-line-scripts) | Environment check, smoke tests, tool-calling training, terminal chat, dataset preparation |

## Quick start

### Prerequisites

- An NVIDIA driver and
  [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html)
  1.19 or newer, with the CDI spec `/etc/cdi/nvidia.yaml` generated. It is usually
  kept up to date by `nvidia-cdi-refresh.service`; otherwise run
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
- Docker 28 or newer (the GPU is attached through Docker's native CDI support).
- Your user in the `docker` group (one-time):

```bash
sudo usermod -aG docker $USER
newgrp docker   # or log out and back in
```

### Install and start

```bash
cp .env.example .env       # set JUPYTER_PASSWORD and HF_TOKEN
docker compose build       # the first build pulls the official image; large, takes a while
docker compose up -d
docker compose exec unsloth python /workspace/work/check_env.py   # check GPU, CUDA and Unsloth
```

`HF_TOKEN` is needed for gated models such as Gemma. It can also be entered later in
the training form.

### Your first training job

1. Open <http://localhost:6003>.
2. On **Overview**, pick the **Qwen 3.5 + FineTome** preset. It runs 100 steps on
   3,000 samples, enough to check the whole pipeline.
3. Press **Start training** and follow the log under **Job history**.
4. The finished adapter appears under **Adapters** and in
   `work/outputs/<name>-<id>/adapter/`.

## Services and security

| Service | Location |
|---|---|
| LoRA Forge WebUI | http://localhost:6003 |
| WebUI API documentation | http://localhost:6003/api/docs |
| JupyterLab | http://localhost:6001 (password: `JUPYTER_PASSWORD` in `.env`) |
| Unsloth Studio (optional) | http://localhost:6002 |
| SSH | port 6022 |

> **The WebUI has no authentication, and the compose ports listen on all
> interfaces.** On an untrusted network, change `"6003:8080"` in
> `docker-compose.yml` to `"127.0.0.1:6003:8080"` and connect through an SSH port
> forward. Do not expose it to the internet without authentication and TLS.

How secrets are stored:

- **The Hugging Face token** is written only to `webui-data/hf_token` (mode 0600),
  never to job settings or logs. Without one, jobs use `HF_TOKEN` from `.env`.
- **The API key for a reasoning server** is passed to that job only and kept in
  memory. It is never written to job records, logs or the command line, so enter it
  again when you resume a run.

## WebUI guide

### Interface language

Choose the language from the menu in the top bar: 繁體中文, English, 日本語, 한국어 or
简体中文. The first visit follows the browser's language, and falls back to English if
none of them match. The choice is remembered in that browser. Switching does not
reload the page, so a half-filled form is kept.

Messages from the server are translated too. Job logs are not: they show the
training process's own output, where LoRA Forge's lines are in Traditional Chinese.

### Overview

- Service health, GPU utilization, VRAM, temperature and free disk space, refreshed
  every 8 seconds.
- The current job, with a link to its live log.
- The four presets as starting points.

### New training

The form has four parts: model and output, dataset, LoRA configuration, and
optimization and schedule. A summary beside it shows the effective batch size,
training length and precision before you start. All options are explained in
[Training settings](#training-settings).

**Presets** fill in the form and can be adjusted afterwards:

| Preset | Model | Data | Length | Notes |
|---|---|---|---|---|
| Qwen Chat | `unsloth/Qwen3.5-9B` | FineTome-100k, 3,000 samples | 100 steps | Smoke test on general chat; 4k context |
| Qwen FABLE | `unsloth/Qwen3.5-9B` | Complete-FABLE traces, 3,000 samples | 100 steps | Tool calls and coding traces; trains only the final answer; 8k context |
| Gemma 4 | `unsloth/gemma-4-12b-it` | FineTome-100k, 3,000 samples | 100 steps | Language layers only, vision tower untouched; 2k context |
| Qwen4 MoE | Local Qwen4 35B-A3B | Keeps the dataset you already chose, all samples | 1 epoch | A full run, not a smoke test; see [Training Qwen4](#training-qwen4-35b-a3b-moe) |

**Load past settings** refills the form from any earlier job. The Hugging Face token
is not part of it.

### Job history

- The log updates live while a job runs. Closing the page does not stop the job.
- **Cancel** stops the training process. Checkpoints already saved are kept.
- **Retry** is available for failed and cancelled jobs. It uses the same settings and
  output directory, and resumes from the last checkpoint if there is one.
- **Load settings** copies a job's settings into a new form.
- Each job records the Unsloth slot and commits it ran with.

Only one training job runs at a time. Training and reasoning generation on a local
server also exclude each other, because both need the GPU.

> **Restarting or recreating the `lora-webui` container ends a running training
> job.** It is then marked as failed, and Retry continues from the last checkpoint.

Each job writes to `work/outputs/<output name>-<first 6 characters of the job ID>/`:

| Path | Contents |
|---|---|
| `adapter/` | The finished LoRA adapter and tokenizer |
| `checkpoints/` | The two most recent checkpoints |
| `run_config.json` | The settings the job ran with |
| `metrics.json` | Training metrics, sample count and peak VRAM |

### Adapters

Scans `work/outputs/` for finished PEFT adapters and shows the base model, rank, size
and completion time. The path can be copied with one click; it is the path inside the
container.

### Datasets

Open [Datasets](http://localhost:6003/#datasets). Download, conversion and training
are independent. Conversion can clean up output tags without changing the source files.

1. **Choose files.** Put UTF-8 JSONL, gzipped JSONL, CSV or Parquet files in
   `work/datasets/` and refresh. Search paths and select shards with the same schema.
   To download source files, enter a dataset ID and revision (default `main`) on
   the Hugging Face tab and select shards. Downloads preserve subfolders, use the
   listed commit and reuse the WebUI token or `HF_TOKEN`.
2. **Review the mapping.** The first five rows supply the initial suggestions.
   Map Q&A, instruction plus input, one sample per language, OpenAI messages
   and tools, ShareGPT, prompt/completion or plain text. Templates save the
   mapping, system prompt and split settings in the current browser.
3. **Compare the preview.** In Q&A and language expansion modes, select one or
   more outputs. The converter joins them in selection order using the separator.
   Uncheck and recheck a column to move it to the end. For Muse, each nonempty
   `summary_ja` or `summary_en` produces a conversation with the same merged
   `character → copyright → summary_tags` answer. Character and franchise tags
   are copied directly without checking the description. Deselect either as needed.
   - **A1111 tag format** replaces underscores with spaces and escapes parentheses in tag arrays.
   - **Remove empty tags** trims whitespace and discards blank and null tags.
     Rows with no remaining output are skipped and counted in the job details.
   - **Remove duplicate tags** keeps the first occurrence of each tag across the
     selected outputs within a row. Matching is case-sensitive after formatting
     and optional trimming. The options work independently. Existing single-column
     templates keep their original behavior.
4. **Export** to a new `work/datasets/<name>/train.jsonl`. Validation defaults to
   0%. To reserve validation samples, choose a grouping column such as `id`.
   A stable hash assigns groups before language expansion. The percentage is
   approximate. Groups assigned to validation go to `validation.jsonl`.
5. **Load the result into the training form.** This sets the directory, format,
   split (`train`) and sample limit (0). Review the model and training settings
   before starting a run. The validation file is available for separate evaluation.

One dataset job runs at a time in the background. Progress, counts, cancellation
and errors appear below the preview. For a mapping error, check the indicated
file and record, then export again. Failed or cancelled jobs discard partial files.
Existing output folders are never overwritten.

### Reasoning distillation page

Generates missing reasoning for a dataset and builds a training file from it. See
[Reasoning distillation](#reasoning-distillation).

### Unsloth version page

Updates, switches and rolls back Unsloth. See
[Unsloth A/B slots](#unsloth-ab-slots-update-without-rebuilding).

## Training settings

### Model and output

| Setting | Meaning |
|---|---|
| Source model | A Hugging Face model ID, or a path inside the container such as `/workspace/work/models/<name>`. It must be safetensors; a GGUF cannot be trained |
| Model loader | **Auto-detect** recognizes Muse Glimmer by architecture and loads the full model as multimodal. Other names containing `gemma-4` or `-vl` also use the multimodal loader. The rest use the text loader. |
| Output name | Letters, digits, `.`, `_` and `-`. A short job ID is appended |
| HF Hub Token | Optional; saved for later jobs |
| Load in 4-bit (QLoRA) | Greatly reduces the VRAM the model needs. Turn it off for 16-bit LoRA |

### Dataset

The dataset is a Hugging Face ID or a path inside the container, for example
`/workspace/work/datasets/<name>`.

| Data format | Expected columns | What is trained |
|---|---|---|
| ShareGPT conversations | `conversations` (falls back to `messages`) | Roles are normalized, then the model's chat template is applied |
| OpenAI messages / tools | `messages`, optional `tools` | The model's chat template, including tool definitions and `reasoning_content` if the template supports them |
| r0b0tlab trace | `messages` / `tools`, or `messages_json` / `tools_json` | Agent traces, including those stored as JSON strings |
| Prompt + completion | `prompt`, `completion`, optional `tools` | The completion only |
| Plain text column | The column you name (default `text`) | The whole text |
| Complete FABLE row_json | `row_json` | The final assistant message of each trace; traces that cannot be converted are skipped |

| Setting | Meaning |
|---|---|
| Config | The subset to load, for datasets that have several. If no subset has that name, the data directory with that name is tried |
| Split | For example `train`, or a slice such as `train[:1000]` |
| Max samples | 0 uses all samples. The source filter runs before this limit |
| Original source filter | FABLE only: keeps rows whose `first_source_dataset` matches |
| Drop overlong traces | **FABLE only**: drops traces longer than the context. In every other format, longer samples are cut off at the end |

### LoRA configuration

| Setting | Meaning |
|---|---|
| Rank (r), Alpha, Dropout | LoRA size, scaling and dropout |
| Context | Maximum sample length in tokens, from 2,048 to 32,768. Longer contexts need more VRAM |
| Target modules | Comma-separated layer names. The default covers attention and MLP projections. Multimodal models ignore this field and train all attention and MLP layers of the language part |
| Train on assistant turns only | Computes the loss on assistant replies only, in chat formats. Prompt + completion and FABLE always train only the completion; plain text always trains everything |
| Pack short samples | Joins short samples to fill the context. Not recommended for long agent traces |
| Empty think blocks | What to do when the chat template adds an empty `<think>` to replies without reasoning; see below |

**Empty think blocks** apply to the chat formats. Real reasoning is never affected.

- **Train as is**: the empty block counts toward the loss. On a dataset without
  reasoning, this teaches the model to skip thinking.
- **Mask from the loss** (recommended): the block stays in the context but is not a
  training target. Text models only.
- **Remove**: the block is deleted and the reply follows the assistant header directly.

### Optimization and schedule

| Setting | Meaning |
|---|---|
| Batch size, Gradient accumulation | Multiplied together, they give the effective batch size |
| Learning rate, Warmup steps, Weight decay | Standard optimizer settings |
| Max steps, Epochs | Epochs are used only when Max steps is 0 |
| Log every, Save every | Intervals in steps for logging and checkpoints |
| Optimizer | AdamW 8-bit (less VRAM) or AdamW Torch |
| Scheduler | Linear, Cosine or Constant |
| Seed | Fixes the random state |

## Training Qwen4 35B-A3B (MoE)

1. Put the safetensors weights under `work/models/<name>/` and free the GPU, for
   example by unloading any Ollama model.
2. Choose the dataset. For one made with reasoning distillation, press
   **Train with this**.
3. Apply the **Qwen4 MoE** preset. It keeps the dataset path and format, sets Max
   samples to 0 (all) and masks empty think blocks. Change the model path if yours
   differs; the default is in `webui/static/app.js`.

The preset trains attention only: `q_proj,k_proj,v_proj,o_proj` in the full attention
layers and `in_proj_qkv,in_proj_z,out_proj` in the linear attention layers (30 of 40).
Leave out `gate_proj,up_proj,down_proj`. With them, Unsloth adds a separate LoRA for
each of the 256 experts per layer: about 930M parameters at rank 16 instead of 14M,
which does not fit next to the model in 32 GB.

With 4-bit loading, Unsloth quantizes only the routed experts and keeps attention in
16-bit. On an RTX 5090, samples of about 2k tokens take roughly 3.7 s per step (batch
1 × 8) and about 29 GB of VRAM. The first step takes about two minutes to compile.

Things to know:

- **Choose a context that fits your longest sample.** Longer samples are cut at the
  end, which is where a distilled answer sits. "Drop overlong traces" does not help
  here, because it applies to FABLE only.
- **The thinking effort is not passed to the chat template.** Qwen4 training text
  always says `high`, even if the reasoning was generated at `low` or `xhigh`.
- If the model ships a `tokenizer-compat/` directory, its tokenizer and chat template
  are used.

## Reasoning distillation

Chat datasets that contain only `role` and `content` teach a thinking model to skip
its `<think>` phase. Reasoning distillation prevents that. The base model reads the
same system prompt and history, thinks, and writes a reply; its reasoning is stored as
`reasoning_content`. Chat templates such as Qwen's render that as a real `<think>`
block, so the LoRA learns to reason within the dataset's domain.

The source dataset must have a `messages` column (`role` / `content`).

### Workflow

1. Open **Reasoning distillation**, enter the source dataset and the inference server,
   and press **Test connection** to list its models. Use the same base model you will
   train.
2. Press **Start generating**. The run can be cancelled and continued: submitting the
   same output name again skips finished samples.
3. Press **Build train.jsonl** on the dataset card. This applies the length limits and
   can be done while generation is still running.
4. Press **Train with this** to fill in the training form with the messages format and
   empty think blocks masked.

Results are written to `work/datasets/<output name>/`:

| File | Contents |
|---|---|
| `generated.jsonl` | Every generated sample, including rejected ones |
| `train.jsonl` | The training set |
| `meta.json` | Source dataset, model, mode and effort |
| `build_stats.json` | Counts and limits of the last build |

### Settings

| Setting | Meaning |
|---|---|
| Mode | **free** (recommended): the model thinks and replies on its own, and its reply **replaces** the dataset's reply for that turn. **rationalize** (experimental): the model is shown the dataset's reply and writes reasoning that leads to it |
| Turn to fill in | The last assistant turn, or a random one. In free mode, the conversation after that turn is dropped |
| Thinking effort | **Default** turns thinking on and lets the template decide (Qwen4 uses `high`). `low`, `high` and `xhigh` are Qwen4 levels; leave Qwen3.x on Default |
| Inference server | Ollama (`/api/chat`), or llama-server / vLLM (OpenAI-compatible `/v1`) |
| API key | Only for servers that require one, such as vLLM with `--api-key` |
| Samples, Seed | How many samples to draw, and which. Keep the seed when resuming |
| Parallel requests | Match the server's capacity; see below for Ollama's limit |
| num_ctx, num_predict | Context size, and the token limit for reasoning plus reply |
| Retries when cut off | How often to redraw a sample that hit the limit or got stuck in a loop |
| Min / max reasoning length, Min reply length | Samples outside these limits are not used for reasoning |
| Output only samples with reasoning | Off: all samples are written, and only some have reasoning. On: the rest are left out |

- **Use a new output name when you change the thinking effort.** Finished samples are
  skipped, not regenerated, so the levels would be mixed.
- With Ollama, `xhigh` works only for models whose Modelfile declares
  `RENDERER qwen4` and `PARSER qwen4`. Otherwise the job stops with instructions.
- Generation on a server on this machine or the local network cannot run at the same
  time as training. A remote server can.
- The container reaches Ollama on the host through `host.docker.internal`. Change the
  default with `APP_OLLAMA_URL` in `docker-compose.yml`, or the URL in the form.

### Parallel generation with llama-server

Ollama serves the `qwen35` / `qwen35moe` architectures (Qwen3.5, 3.6, 3.8) one request
at a time: `server/sched.go` blocklists them and ignores `OLLAMA_NUM_PARALLEL` (see
ollama/ollama#14510; fix pending in #17144). To generate in parallel, run llama.cpp's
`llama-server` on the same GGUF and choose **llama-server / vLLM** as the inference
server (`--api openai` on the command line). llama-server needs `--jinja`; reasoning
is separated by `--reasoning-format auto`, the default.

Ollama stores the model as a plain GGUF under `$OLLAMA_MODELS/blobs/`, so it does not
need to be downloaded again. On a machine that already has the model:

```bash
GGUF=/workspace/ollama/blobs/$(ls -S /workspace/ollama/blobs | head -1)   # largest blob = the Q6_K model
llama-server -m "$GGUF" --host 0.0.0.0 --port 11434 -a qwen3.8-27b-heretic \
  -ngl 99 -np 12 -c 196608 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning-format auto
```

`-np` is the number of slots; set **Parallel requests** to the same value. `-c` is the
total context shared by all slots (12 × 16,384 here; check the `n_ctx_seq` line in the
log). The official CUDA image `ghcr.io/ggml-org/llama.cpp:server-cuda` runs the same
command with `/app/llama-server` as its entrypoint. Q6_K weights (about 22 GB) plus a
q8_0 KV cache for 12 × 16k tokens fit a 48 GB card; a 96 GB card takes `-np 20`.

### On the command line

`work/rationalize_think.py` does the same work without the WebUI:

```bash
python work/rationalize_think.py --out work/datasets/my-set generate --samples 4000 --parallel 4
python work/rationalize_think.py --out work/datasets/my-set build --only-with-think
```

Set the inference server with `--ollama <URL>` (default `http://localhost:11434`). The
script also has a few options that the form does not: `--timeout`, `--outage-wait` and
`--max-outages` control how long to wait for a slow or unreachable server, and
`--report-every` sets the progress interval. The API key can be passed in the
`THINK_API_KEY` environment variable.

## Unsloth A/B slots: update without rebuilding

The **Unsloth version** page can install a newer unsloth + unsloth_zoo on top of the
Docker image. There are three versions to choose from: the one built into the image,
**Slot A** and **Slot B**.

| Action | What it does |
|---|---|
| **Check for updates** | Compares the version in use with the latest upstream `main` |
| **Update to latest** | Builds the newest pair into the slot that is not in use, tests it, then activates it |
| **Activate** | Switches to the image version, Slot A or Slot B |
| **Roll back** | Returns to the version that was active before |

- An update fetches `main` of
  [unslothai/unsloth](https://github.com/unslothai/unsloth) and
  [unslothai/unsloth-zoo](https://github.com/unslothai/unsloth-zoo), always as a
  pair. It checks them out, applies the managed patches, compiles the code and runs
  `import unsloth` in a fresh process. If any step fails, the active version stays as
  it was.
- A switch takes effect with the next training job. Updating and switching are refused
  while a training job is queued or running.
- Only unsloth and unsloth_zoo change. torch, transformers, trl and the rest come from
  the image. If a new Unsloth needs newer versions of those, the import test rejects
  the update, and it is time to change the [base image](#base-image).
- The first update clones both repositories (about 750 MB of git history), so it needs
  access to GitHub and takes a few minutes. Later updates fetch only what is new.
- JupyterLab and Unsloth Studio always use the image's version.

Each slot has its own compile cache in
`work/unsloth_compiled_cache/slot-<A|B>/`. The slots, git caches and state are in
`webui-data/` (`unsloth_slots/`, `unsloth_sources/`, `unsloth_version.json`).

**Managed patches**: `.patch` files in `patches/unsloth/` and `patches/unsloth_zoo/`
are applied on every update, so local fixes survive. Patches already merged upstream
are skipped and marked as such. See [patches/README.md](patches/README.md).

## Command-line scripts

Run them in the `unsloth` container, for example
`docker compose exec unsloth python /workspace/work/check_env.py`. The training
scripts and `test_chat.py` need a free GPU and have their model and paths set at the
top of the file.

| Script | Purpose |
|---|---|
| `check_env.py` | Checks the GPU, CUDA, Unsloth, bitsandbytes and triton |
| `train_qwen_lora.py` | 100-step QLoRA smoke test with Qwen3.5-9B |
| `train_gemma_lora.py` | 100-step QLoRA smoke test with Gemma 4 12B |
| `train_qwen_toolcall_lora.py` | Tool-calling example using `NousResearch/hermes-function-calling-v1` |
| `test_chat.py` | Chat with a trained adapter in the terminal; set `ADAPTER` first |
| `rationalize_think.py` | [Reasoning distillation](#on-the-command-line) |
| `prepare_danbooru_tags.py` | Builds a tag-completion dataset |
| `prepare_blind_captions.py` | Builds a scene-to-tags dataset (**unfinished**) |
| `webui_runner.py` | The training runner used by the WebUI; takes a job's `config.json`, and `--validate-only` checks it without training |

### Danbooru tag completion

`prepare_danbooru_tags.py` turns the metadata of `nyanko-devs/danbooru2026` into
prompt/completion pairs: given the rating, copyright, character and some general tags,
the model completes the rest. No images are downloaded, but the metadata file is
4.1 GB.

```bash
docker compose exec unsloth python /workspace/work/prepare_danbooru_tags.py \
  --max-samples 500000 --min-score 5 --ratings g,s
```

The output goes to `work/datasets/danbooru-tags/`. Train it with the
**Prompt + completion** format. Other options: `--parquet` (use a local file),
`--output`, `--min-general`, `--max-general` and `--seed`.

### Scene to A1111 tags (blind captions)

For Muse Glimmer 1.5, see the [multilingual conversion guide (Traditional Chinese)](docs/muse-a1111.md).
The runner uses the native chat template's assistant mask. Tag-only answers can omit reasoning.

`prepare_blind_captions.py` turns
[dartags/danbooru-2408-blind-captions](https://huggingface.co/datasets/dartags/danbooru-2408-blind-captions)
(one-sentence Japanese scene summaries paired with Danbooru tags, MIT) into a
messages-format `train.jsonl` that teaches a model to write A1111 prompt tags. Only
tags supported by the text are used. `--mix` shuffles in another messages dataset, so
that one LoRA learns both. Train it with empty think blocks masked, because these
samples have no reasoning.

> **Unfinished**: the filter that drops posts with underage tags or words is not
> implemented yet, and `--ratings`, `--min-chars`, `--min-tags`, `--max-tags` and
> `--block-tags` are accepted but ignored. Two tests in
> `tests/test_prepare_blind_captions.py` fail for this reason. Do not build datasets
> that include q/e ratings with it until the filter is in place.

```bash
python work/prepare_blind_captions.py --shards 3 --max-samples 40000 --r18-ratio 0 \
  --mix /workspace/work/datasets/<name>/train.jsonl
```

## HTTP API

Everything in the WebUI is available over HTTP. Interactive documentation is at
<http://localhost:6003/api/docs>. Error messages are in Traditional Chinese; the WebUI
translates them in the browser.

| Method and path | Purpose |
|---|---|
| `GET /api/health`, `GET /api/system` | Service state; GPU, disk and package versions |
| `GET /api/jobs`, `POST /api/jobs` | List jobs; create a training job |
| `GET /api/jobs/{id}`, `GET /api/jobs/{id}/log?offset=` | One job; its log from a byte offset |
| `POST /api/jobs/{id}/cancel`, `POST /api/jobs/{id}/retry` | Cancel; retry from the last checkpoint |
| `GET /api/adapters` | List finished adapters |
| `GET /api/datasets/files`, `POST /api/datasets/hub` | List local or Hugging Face data files |
| `POST /api/datasets/preview` | Preview source and mapped samples |
| `POST /api/datasets/download`, `POST /api/datasets/convert` | Download shards or export a training dataset |
| `GET /api/datasets/jobs`, `POST /api/datasets/jobs/{id}/cancel` | List or cancel dataset jobs |
| `POST /api/think/generate`, `POST /api/think/build` | Generate reasoning; build `train.jsonl` |
| `GET /api/think/jobs`, `GET /api/think/jobs/{id}`, `GET /api/think/jobs/{id}/log` | Reasoning jobs and logs |
| `POST /api/think/jobs/{id}/cancel` | Cancel a reasoning job |
| `GET /api/think/datasets`, `GET /api/think/ollama` | Generated datasets; models on an inference server |
| `GET /api/unsloth/version?check_remote=` | Unsloth versions, optionally checking upstream |
| `POST /api/unsloth/version/update`, `/activate`, `/rollback` | Manage slots; the body needs `"confirmation"` set to `UPDATE`, `ACTIVATE` or `ROLLBACK`, and `activate` also needs `"slot"` (`image`, `A` or `B`) |

```bash
curl -X POST http://localhost:6003/api/jobs -H 'Content-Type: application/json' \
  -d '{"model": "unsloth/Qwen3.5-9B", "dataset": "mlabonne/FineTome-100k", "dataset_format": "sharegpt", "output_name": "api-test", "max_steps": 100}'
```

## Environment internals

### Directory layout

```
llm_lora_train/
├── Dockerfile             # Official unsloth/unsloth image (pinned by digest) + WebUI dependencies
├── docker-compose.yml     # GPU (Docker native CDI), ports, volumes
├── .env.example           # Environment variable template (copy to .env)
├── DESIGN.md              # WebUI design system
├── patches/               # Managed patches for the Unsloth A/B slots
├── webui/                 # FastAPI backend
│   └── static/            # Vanilla JS frontend; i18n/ holds the language files
├── tests/                 # pytest suite
├── webui-data/            # Jobs, logs, HF token, Unsloth slots (created at runtime)
└── work/                  # Mounted at /workspace/work
    ├── *.py               # Training runner and command-line scripts
    ├── patches/           # Compile-cache repair (see below)
    ├── models/            # Local models (not in version control)
    ├── datasets/          # Generated datasets (not in version control)
    └── outputs/           # Checkpoints and adapters (not in version control)
```

Downloaded Hugging Face models are kept in the Docker volume `hf-cache`, so rebuilding
the containers does not download them again.

### WebUI environment variables

Set in `docker-compose.yml`; the defaults there normally do not need changing.

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Hugging Face token used when none was saved in the WebUI |
| `APP_OLLAMA_URL` | Default inference server for reasoning distillation |
| `APP_DATA_DIR`, `APP_OUTPUT_DIR`, `APP_WORK_DIR` | Locations of WebUI data, training output and the work directory |
| `APP_TRAIN_RUNNER`, `APP_THINK_SCRIPT` | Training runner and reasoning script |
| `APP_UNSLOTH_PATCH_DIR` | Managed patches |

### Base image

The training stack (unsloth, unsloth_zoo, transformers, trl, torch) comes from the
official `unsloth/unsloth` image, pinned **by digest** in the `Dockerfile`
(`ARG UNSLOTH_IMAGE`), so a build never changes it silently. To move to a newer image,
look up its digest (`docker buildx imagetools inspect unsloth/unsloth:<tag>`), update
the ARG, rebuild, and run a 100-step smoke job. The build prints the resolved versions.

Two packages are upgraded on top of it: `transformers==5.27.1` (the image ships
5.18.0, but Qwen4's `qwen4_moe` needs 5.26+) and `datasets==5.2.0` (needed for the
matching `huggingface-hub` 2.x). Remove both pins once the base image ships
transformers 5.26 or newer.

Nightly images since 2026-09 keep the virtual environment at `/opt/unsloth-venv`. The
Dockerfile links it to `/opt/venv`, so `/opt/venv/bin/python` always works.

### GPU access through CDI

The compose file uses Docker's native CDI support (`driver: cdi`,
`nvidia.com/gpu=all`) instead of `gpus: all`. The legacy NVIDIA runtime hook changes
device permissions behind systemd's back, so a `systemctl daemon-reload` on the host
can take the GPU away from a running container; training then fails with
`Can't initialize NVML`. With CDI the permissions are part of the container's OCI
spec, which avoids the problem. The setting affects only this project.

`ipc: host` is required: without it, DataLoaders with several workers run out of
shared memory.

### Compile-cache repair (`work/patches`)

unsloth_zoo generates `work/unsloth_compiled_cache/` from the source of transformers
modules. The `@force_accelerate_hooks` decorator in transformers 5.14 lacks
`functools.wraps`, so the code generated for Qwen3.5/3.6 (the GatedDeltaNet layer)
crashes with `NameError: name 'args' is not defined`.

The runner prevents this at every training start: it repairs broken files already in
the cache, or deletes them so that they are generated again, and it restores the
original functions so that new files are correct. No manual steps are needed after an
upgrade. When the log no longer shows the line 「Unsloth 快取修補」 after an upgrade,
upstream has fixed the bug and this workaround can be removed. See
[work/patches/README.md](work/patches/README.md) (in Chinese).

## Development

```bash
docker compose run --rm --no-deps --entrypoint /opt/venv/bin/pytest webui -q /workspace/tests
node --check webui/static/app.js && node --check webui/static/i18n.js
```

Two tests in `test_prepare_blind_captions.py` are expected to fail until that script is
finished.

Files under `webui/static/` are served directly, so a page reload is enough to see
changes. Changes to the Python backend need a restart of the `webui` service, **which
ends a running training job**.

### Translations

The Traditional Chinese text in the source is the key, and each file in
`webui/static/i18n/` maps it to one language: `ui` for interface text and `server` for
backend messages. A missing entry is shown in Traditional Chinese.

- **After changing or adding interface text**, update every language file.
  `tests/test_i18n.py` fails if an entry is missing or no longer used, or if a
  placeholder such as `{name}` was lost.
- **To add a language**, add it to `LANGUAGES` in `webui/static/i18n.js` and in
  `tests/test_i18n.py`, then create `webui/static/i18n/<code>.json` with the same
  entries.

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE)
or later. Unsloth and unsloth_zoo are separate upstream projects under their own
licenses; this repository does not include their source.
