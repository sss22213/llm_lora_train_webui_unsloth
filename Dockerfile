# 基底:Unsloth 官方映像檔
# 已內含 CUDA 12.8+、PyTorch、bitsandbytes、xformers、triton,
# 並支援 Blackwell / RTX 5090(sm_120),另附 JupyterLab 與 Unsloth Studio
# 釘住 digest：`docker compose build` 才不會因為上游 :latest 移動而悄悄換掉整套
# torch / transformers（2026-09-13 就是這樣把驗證過的環境換成 torch 2.11 nightly）。
# 要換版本時改這裡並重新驗證；`sudo docker images --digests unsloth/unsloth` 可查本機還有哪些。
#   v0.1.935-beta（2026-12-15；torch 2.11.0+cu128、trl 1.20.0、unsloth 2026.12.9）：
ARG UNSLOTH_IMAGE=unsloth/unsloth@sha256:159bac4dddf8c3c01e04ae74bd6d33afdeaca22102ffc95b9a04f89687a416f0
# 上一版，出問題時換回這行重建，
# 並拿掉下面的 transformers / datasets 釘版（2026-09-12 nightly，transformers 5.17，不支援 Qwen4）：
#   unsloth/unsloth@sha256:f2aeafc71364cce28cec99781ba15572ef2f46f6f8107604151c91d465a52642
FROM ${UNSLOTH_IMAGE}

# 訓練生態系（unsloth、unsloth_zoo、trl、torch 2.11）採用映像檔內建、上游一起
# 測過的組合；例外是下面釘版的 transformers 與 datasets。要換整套版本就改上面
# 的 digest 重建。
#
# 只想換 unsloth / unsloth_zoo 這一對（純 Python）時不必重建：WebUI「Unsloth
# 版本」頁會把上游最新版建進 webui-data/unsloth_slots 的 A/B slot，訓練任務以
# PYTHONPATH 蓋過這裡內建的版本。torch / transformers / trl 仍以映像檔為準，新版
# unsloth 需要更新的相依套件時，slot 的 import 測試會擋下更新，那時才需要換 digest。
#
# 整個容器直接以 root 執行（映像檔 2026-09 起預設即 root），訓練輸出與掛載目錄
# 不再有所有權問題。
USER root
# 官方映像檔的 venv 路徑曾從 /opt/venv 改為 /opt/unsloth-venv（2026-09 nightly）。
# 這裡統一以 /opt/venv 為準：若映像檔沒有 /opt/venv 就建 symlink 指向實際的
# venv，之後所有 pip/python 一律走 /opt/venv，docker-compose 的 entrypoint、
# README 與舊任務紀錄裡的 /opt/venv/bin/python 都不必跟著改。
RUN if [ ! -e /opt/venv ]; then \
      for candidate in /opt/unsloth-venv /opt/unsloth-studio/.venv; do \
        if [ -x "$candidate/bin/python" ]; then ln -s "$candidate" /opt/venv && break; fi; \
      done; \
    fi \
 && test -x /opt/venv/bin/python \
 && /opt/venv/bin/python -c "import sys; from importlib.metadata import version as v; \
      print('python', sys.version.split()[0], '|', ' | '.join(f'{n} {v(n)}' for n in \
      ('torch','transformers','trl','unsloth','unsloth_zoo','peft','bitsandbytes','xformers','triton')))"
ENV PATH=/opt/venv/bin:$PATH
# 基底映像檔的 transformers 是 5.18.0，Qwen4（qwen4_moe）要 5.26 以上才有；
# datasets 跟著升級，因為 4.8.5 不接受新版 transformers 需要的 huggingface-hub 2.x。
# unsloth 2026.12.9 宣告的上限仍是 5.18.0（main 已放寬到 5.27.1），pip 會因此警告；
# 2026-12-17 以縮小版 Qwen4 在 CPU 上跑完整個訓練流程，內建版與 main 都正常。
# 基底映像檔內建的 transformers 到 5.26 以上之後，這一段就可以移除。
RUN /opt/venv/bin/python -m pip install --no-cache-dir "transformers==5.27.1" "datasets==5.2.0" \
 && /opt/venv/bin/python -c "import transformers.models.qwen4_moe, datasets; \
      print('transformers', transformers.__version__, '| datasets', datasets.__version__)"
RUN mkdir -p /workspace/.cache/huggingface /workspace/work

# 獨立的 LoRA Forge WebUI。與 Unsloth Studio 使用同一個映像與 Python
# 環境，但由 docker-compose 以不同 entrypoint 啟動。
COPY requirements-web.txt /tmp/requirements-web.txt
RUN pip install --no-cache-dir -r /tmp/requirements-web.txt

# 「Unsloth 版本」頁以 git 抓取上游並建置 A/B slot；基底映像檔沒有 git 時才安裝。
RUN command -v git >/dev/null \
 || (apt-get update && apt-get install -y --no-install-recommends git \
     && rm -rf /var/lib/apt/lists/*)

WORKDIR /workspace
