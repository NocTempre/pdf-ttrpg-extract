---
type: guide
title: Local compute
description: Running extraction and the tag stage on your own machines: what each kind of device can do for this pipeline, the container that runs it as a service, and model endpoints.
---

# Local compute

**Audience**: anyone setting up a machine of their own to run this tool or to serve a model to it.

Three stages need real compute. Every other stage is pure Python over saved files and runs in seconds on any CPU.

| Stage | What it runs | Where local hardware helps |
|-------|--------------|----------------------------|
| `extract` | Docling's layout and table models (PyTorch) | `extract --device cuda` runs them on an NVIDIA card; a strong CPU works too |
| `ocr` | RapidOCR's three small models (ONNX Runtime) | `ocr --device cuda` runs them on an NVIDIA card; 8 processor cores read a page in 5 to 7 seconds |
| `witness` | PaddleOCR's table cell detector (ONNX Runtime) and, with `--read`, PaddleOCR-VL-1.6 (PyTorch) | The detector: about 0.3 s a table on 4 cores. The vision model: 3.2 GB of memory, 12 s to several minutes a table on a processor; `--device cuda` is not tried on any card yet |
| `tag-local` | A language model, one request a page | Sends the tag requests to OpenAI-compatible servers on the owner's machines instead of the batch API (D63) |

Statements in the body describe this tool's code and tests. What depends on the hardware and on third-party software is under [Open Questions](#open-questions) until a probe or a run settles it.

## Two rules that shape the setup

- One extraction per book, from one device. `extraction_id` is a digest of the Docling version and every block (`models.py`, `BookBlocks.extraction_id`); a device that moves a box or reorders a block makes another extraction. What was stored on the old one goes to the new one only where a page still reads the same or a block is unchanged (D165); the rest is asked, and ruled on, again. So a book is not re-extracted only to move it to a GPU.
- An update of the program, a newer Docling included, extracts nothing again. The service extracts a book only when it has no stored extraction: a new book, or one started over. To try a newer Docling on a book first, extract it under a second name by hand and compare: `ttrpg-extract extract --book NAME2 FILE.pdf`, then `ttrpg-extract compare --book NAME --with NAME2`.
- One model per run. `tag-local` asks each endpoint for `/v1/models` and leaves out any endpoint that does not list the `--model` name; a run that holds one model's answers refuses another model. Several machines speed up one run only when they serve the same model under the same alias at the same quantisation. Machines serving different models make separate runs, compared as alternatives.

## What each kind of device can do

| Device | Extraction and OCR | Model endpoint |
|--------|--------------------|----------------|
| Processor | `--device cpu` | Slow |
| NVIDIA card, Turing (GTX 16, RTX 20) or later | `--device cuda` (Q3) | What its memory holds: at 4 GB, about 3 to 4B at 4-bit with 16k context (Q4) |
| Integrated Radeon GPU | No (Q1) | llama.cpp Vulkan, with models as large as the system's memory allows (Q2) |
| NVIDIA Jetson | Not planned (Q5) | llama.cpp CUDA; at 8 GB, about 7 to 8B at 4-bit (Q4) |
| NPU | No (Q6) | No (Q6) |

## Probe each machine first

Run these and keep the output; it answers several open questions.

```bash
lscpu | head -20; free -g; lspci | grep -Ei 'vga|3d|display'
```

```bash
nvidia-smi
```

```bash
vulkaninfo --summary
```

On a Jetson:

```bash
cat /etc/nv_tegra_release; free -g; nvcc --version
```

A Jetson that has been off for a while is brought up to date before building anything: note the L4T release above, then read NVIDIA's JetPack release notes for it before upgrading, since the llama.cpp build steps differ between JetPack 6 and 7 (Q5).

On Proxmox, run the probes on the host, then set up containers as in [Proxmox containers](#proxmox-containers); the remaining steps run inside them.

## Proxmox containers

Each part runs in its own LXC container on the Proxmox host, so a part can be rebuilt, snapshotted, or moved to new hardware without touching the others. The tool knows endpoints only by URL and Docling devices only by name, so replacing a card changes container configuration, not code. What a hardware change does to stored data is set by the two rules above: a book extracted on a new device is a new extraction, and a new model is a new run.

| Container | Runs | Devices passed in |
|-----------|------|-------------------|
| `ttrpg` | this tool: `extract` and every later stage | the NVIDIA nodes, for `extract --device cuda` |
| `llm-vulkan` | `llama-server` on the iGPU | the iGPU's render node |
| `llm-cuda` | `llama-server` on the NVIDIA card | the NVIDIA nodes |
| `train` (optional) | fine-tuning, see below | the NVIDIA nodes |

- A Jetson runs JetPack on its own hardware, outside Proxmox, and is set up as in [Model endpoints](#model-endpoints-with-llamacpp).
- Containers that share a card share its memory: on a small one, run one of `ttrpg`, `llm-cuda`, and `train` at a time.
- An LXC container uses the host's kernel driver, so several containers can use one GPU; a VM with PCIe passthrough takes the card away from the host and every other guest.

### On the host

1. Find the device nodes and their groups (Q10):

    ```bash
    ls -l /dev/dri /dev/dri/by-path /dev/nvidia* /dev/kfd; getent group video render
    ```

2. Tell the two render nodes apart; vendor `0x1002` is AMD, `0x10de` is NVIDIA:

    ```bash
    for n in /sys/class/drm/renderD*; do echo "$n $(cat $n/device/vendor)"; done
    ```

3. Install the NVIDIA driver on the host with the kernel headers for the running Proxmox kernel (`proxmox-headers-$(uname -r)`), and check it before any container:

    ```bash
    nvidia-smi
    ```

4. Make sure `/dev/nvidia-uvm` exists after every boot, since CUDA needs it and it is created only on first use (Q10):

    ```bash
    nvidia-modprobe -u -c=0
    ```

### Container configuration

Proxmox VE 8.2 and later pass devices with `devN` entries in `/etc/pve/lxc/<id>.conf`, or with Resources > Add > Device Passthrough in the web UI. `gid` is the group inside the container that may use the node (`video`, 44 on Debian; `render` varies, Q10).

NVIDIA, for `ttrpg`, `llm-cuda`, and `train`:

```
dev0: /dev/nvidia0,gid=44
dev1: /dev/nvidiactl,gid=44
dev2: /dev/nvidia-uvm,gid=44
dev3: /dev/nvidia-uvm-tools,gid=44
```

The iGPU, for `llm-vulkan`, with the AMD render node found in step 2 and the container's `render` group id:

```
dev0: /dev/dri/renderD128,gid=RENDER_GID
```

Inside each NVIDIA container, install the userspace driver of exactly the host's version without kernel modules (for NVIDIA's installer, `--no-kernel-modules`), then check `nvidia-smi` there. A host driver upgrade breaks these containers until each is given the same version.

Inside `llm-vulkan`, install the Mesa Vulkan driver and check that the device is the Radeon, not `llvmpipe` (the CPU fallback):

```bash
apt install mesa-vulkan-drivers vulkan-tools && vulkaninfo --summary
```

### Data, network, snapshots

- Put the data directory on host storage and bind-mount it into `ttrpg` (and `train`), for example `mp0: /srv/ttrpg,mp=/srv/ttrpg`. In an unprivileged container, user 1000 inside is user 101000 on the host, so the host directory is owned by 101000.
- The model containers need no data directory: they receive pages over HTTP and keep nothing, provided prompt logging is off.
- Give the model containers fixed LAN addresses, and allow their ports in the Proxmox firewall only from the machine that runs `tag-local`.
- Snapshot each container once its GPU check passes (`pct snapshot <id> gpu-ok`), and again before a driver or hardware change; a rollback is then one command.

## The service: a folder in, finished books out

`ttrpg-extract serve` watches a folder and moves every PDF in it through the pipeline (D112): extraction, calibration, OCR, the outline (only within a spending limit), the source document with its pictures, tables, tags and highlighted pages, and the OCR comparison. It runs in the `ttrpg` container above. The same command runs on any machine; the container only keeps it running.

### Set up the container

1. In the Proxmox host's shell, as root:

    ```bash
    bash -c "$(curl -fsSL https://raw.githubusercontent.com/NocTempre/pdf-ttrpg-extract/main/deploy/create-container.sh)"
    ```

    It takes the next free container id and a storage that holds containers, shows what it will make, and asks once. The result is one unprivileged Debian 13 container with 8 cores, 16 GB of memory, 40 GB of disk, and the host folder `/srv/ttrpg` in it. To choose, set the variables named at the top of [create-container.sh](../deploy/create-container.sh) before the line, or give an id and a folder after it: `bash -c "$(curl ...)" -- 120 /srv/books`. The installer downloads PyTorch, Docling, and the OCR engine, several GB; Docling fetches its layout models when the first book is extracted.

2. With an NVIDIA card in the host (Turing or later, driver 580 or later), the container gets it:
    - A host without a driver is offered one, after a question of its own. If `nouveau` or `nova` holds the card, the host has to be restarted once, and the same line run again.
    - The distribution's own NVIDIA packages (Debian 13 has 550, too old for CUDA 13 and for Proxmox's newer kernels) are removed first, after another question that lists them. What apt would take with them is checked, and the script stops if the host needs any of it.
    - The script installs no kernel. It builds the driver for the kernel that runs and for the newest one installed, which the next start uses, and says so if the second fails.
    - A kernel update whose driver build fails leaves the kernel package half installed. `dpkg --audit` prints nothing on a host that is safe to restart.
    - The container gets the libraries of the host's driver version, and the host a unit that makes the card's device nodes at every start, since a container does not start without a node it was given.
    - The card is used only if [check_card.py](../deploy/check_card.py) passes, which makes PyTorch and the OCR engine each compute something on it. Otherwise everything runs on the processor, and the installer says so.
    - When the host's driver changes, the container needs the same version again: run NVIDIA's installer in it with `--no-kernel-modules`.
    - `NVIDIA=no` before the line leaves the card out.

3. While the repository is private, the line above finds nothing. Copy the script to the host and run it there; it stops once and shows a key to add under the repository's Settings > Deploy keys, without write access. `ARCHIVE` installs from a `git archive` file instead. A container made while the repository was public cannot update itself once it is private.

4. `pct enter ID` on the host opens a shell in the container without a password. The web console asks for one, and none is set: `passwd` in that shell sets root's.

5. Put PDFs in `/srv/ttrpg/inbox` on the host, in folders or not. Open `/srv/ttrpg/data/index.html`: each book, where it stands, what it waits for, and links to its document and highlighted pages. The log is `pct exec ID -- journalctl -u ttrpg-extract -f`.

On a machine made another way (it needs Python 3.12 or later), put a checkout at `/opt/ttrpg-extract` and run `/opt/ttrpg-extract/deploy/install.sh` as root.

### The web page

`http://ADDRESS:8080` has four tabs: **Extraction**, **LLM**, **Builds** and **Inspect**. The first three are queues, and each has its own list of what is done (D168):

- **Extraction** is what this machine does to a book by itself: extract the PDF, store its stream, draw its pages, read it by OCR, and the steps made from those. A book is done here when these are, whatever a model still owes it. "Add PDFs" sends files from the browser to the inbox. With "New books wait until I add them" a book not seen before is listed crossed out. A crossed-out book has no step of any queue done.
- **LLM** is what is asked of models. A book is done here when every step that is on for it is answered. One for which no model is picked stands under "Nothing asked". What is out at a model now stands at the top.
- **Builds** has the form that makes a version, the builds that wait, those that stopped, and those that are made.

Press a column's heading to sort by it, and again to turn it round. In a queue, "#" is the order the books are worked in, and only while sorted by it can a book be dragged or moved by its arrows. The extraction and LLM queues follow one order. Tick several books to do something to all of them; what is ticked in one queue is not ticked in the other. The line under the tabs says what runs now, the money held and the disk left. A pause takes effect after the step that runs. The files of a book open only when the page has a password.

The round arrow beside a step does that step again from nothing; for several books, tick them and use "Do again", or "LLM tasks" for a step that asks a model. What the step had made is moved to `_service/cleared` in the data folder, where the last one of each step stays. The arrow at "PDF extracted" starts the whole book over and sets its answers aside too; the rulings on blocks that come out unchanged are kept, and so is each answer whose request reads the same as before for the same model, and only the rest is asked and paid for again (D165). Any other step that asks a model costs again, within the limit. "Try again" is for a step that stopped, and keeps what it had done.

The Builds tab makes a version of one book, or of several in one file: an SRD (the rules only), a player version (no spoilers, nothing for the judge only), or a primer (the lore and what the players' choices are like, no rules, no spoilers, nothing for the judge). It needs a model named for `sort`. A book that is not sorted yet goes to the top of the queue and the build waits for it. The files are in `_exports` of the data folder. 

The Inspect tab is for reading what was made of a book. At the left stand the books, with a search field, and the contents of the open one: press a chapter to go to its page. The arrow keys turn the page. "Pages" puts any two of these side by side: the page as printed, the PDF itself, the highlighted tags, the extracted text as it reads, the same with its tags and what each version made of every passage, the OCR text, and the OCR lines where they stand on the page. What one reading has and the other has not is coloured. "Tables" shows each table as printed beside its cells, "Pictures" is a gallery, "Book style" lists the fonts, sizes and colours each kind of text is set in, the backgrounds and ornaments that repeat, the metadata and the bookmarks, "Abbreviations" is a table, and "OCR differences" lists every place where the two readings disagree. Each view links the raw file it was read from. The paragraphs of the OCR text are put together from where its lines stand, for the eye only: a table comes out column by column there.

Under "Models and spending", on the LLM tab, it sets which model is asked for what, and the limit in dollars. It can do so only with a password under `[panel]` in the settings; the installer makes one up and prints it, and any user name will do. What is set there goes before the settings file until that value is changed in the file. The page is plain HTTP, so keep it inside a home network. `port = 0` under `[panel]` in the settings turns it off.

### In and out on network drives

The container can serve its own two folders as Windows (SMB) drives, so nothing else has to be set up. In the container (`pct enter ID`):

```bash
apt-get install -y samba
cat >/etc/samba/smb.conf <<'EOF'
[global]
   server role = standalone server
   server min protocol = SMB3
   map to guest = never
   disable spoolss = yes
   load printers = no
   smb2 leases = no
   oplocks = no
[books-in]
   path = /srv/ttrpg/inbox
   read only = no
   valid users = ttrpg
   force user = ttrpg
[books-out]
   path = /srv/ttrpg/data
   read only = yes
   valid users = ttrpg
   veto files = /_service/tagstore/ties/trials/parts/outline/ocr/tags/marking/index/audience/docling.json/blocks.json/profile.json/ledger.json/
EOF
testparm -s >/dev/null && systemctl restart smbd
```

```bash
smbpasswd -a ttrpg
```

The service writes these folders beside Samba, which does not see it do so. Without the two lines on leases and oplocks Windows goes on showing an old list of files.

The drives are then `\\ADDRESS\books-in` and `\\ADDRESS\books-out`, for the user `ttrpg` and that password. Give the container a fixed address in the router.

For folders on another machine (a NAS), an unprivileged container cannot attach the drive itself:

1. Attach it on the Proxmox host in `/etc/fstab`, for SMB with the options `credentials=FILE,uid=101000,gid=101000,_netdev,nofail,x-systemd.before=pve-guests.service`, so it is there before the containers start.
2. Give it to the container: `pct set ID -mp1 /mnt/books,mp=/mnt/books`, then `pct reboot ID`.
3. Make the two folders on it, name them under `[folders]` in `/etc/ttrpg-extract/settings.toml`, and `systemctl restart ttrpg-extract`.

The service copies between those folders and its own disk, so it goes on when the drive is away and says so on the status page. A PDF is taken once it has stopped changing. What is made to be read goes out: the documents with their pictures, tables and highlighted pages, the SRDs, and the status page. Nothing is deleted on either side.

### Let it spend

Nothing is sent until a model is named, and naming it is the go-ahead on spend, up to the limit. **A limit of 0 turns the check off**: every book in the queue is then sent, whatever it costs. (A model on a machine of your own or on a plan needs neither: see [Connections](#connections-other-accounts-apis-and-servers-of-your-own).)

1. Put the API key in `/etc/ttrpg-extract/settings.toml`, as `key` under `[api]`. Only root and the service can read that file. A key in `/etc/ttrpg-extract/anthropic-api-key.txt` is used when the settings hold none.
2. On the web page, under "Models and spending", choose a model for each thing to be asked and set the limit. Or name them in the settings file under `[models]` and `[budget]`, then `systemctl restart ttrpg-extract`.

A batch goes out only if the most it could cost fits under what is left of the limit, counting every batch still out at its most. What was spent is in `/srv/ttrpg/data/_service/spend.jsonl`. Books done without the model get their outline, and their document again, once there is room.

### LLM tasks of one book, stored runs, and cancelling

"LLM tasks" in a book's row, or over several ticked books, opens the controls of what is asked of models.

- **Ask.** For each task pick a model and press "Add to queue". It goes for those books only, whatever is picked for all. "Do not ask" leaves the task out for them.
- **Stored runs.** Every answer paid for is kept, with its model, its cost, and when it came. The one in use is what the document is made from. "Use" puts a stored one in its place, asks nothing, and stores the other. Only "Delete" removes a run. They lie in `_service/runs` of the data folder.
- **Cancel.** In the same place, or beside a batch under "Out at a model now". What the API answered before it stopped is billed, collected, and stored; the task is not asked again for that book until you pick a model for it. The money counted for it is corrected when the batch has ended, usually after some minutes. A batch that has ended already is not cancelled but collected and stored. One whose answers cannot be collected is counted at the most it could cost and stored as it is; money held for a batch whose record is gone is counted the same way and closed. A batch sent before its task's model was changed, and left out beside the answer now in use, is collected and stored by itself.

What you ask for here is done between two steps; a step that runs, such as OCR, is let finish first.

A book is called by the title its PDF gives, or else by its file's name. The pencil beside it changes that. Its short name, its folder and its files stay as they are.

### Connections: other accounts, APIs, and servers of your own

Under "Models and spending" on the web page, "Connections" lists the places where models are asked. Anthropic's batch API is always there. Add others with "Add a connection", give the address and the key, and press "Test, and find its models", which costs nothing. Every step then offers the models of every connection, so the outline can go to one and the tags to another.

| Kind | What it is | Cost |
|------|------------|------|
| Anthropic | The batch API, also with a second account's key | Half price; most answers within the hour |
| OpenAI-compatible | Any server with `/v1/models` and `/v1/chat/completions`: OpenAI, OpenRouter, Gemini, or Ollama, llama.cpp, LM Studio and vLLM on a machine of your own | The prices you enter for each model |
| Claude Code | The `claude` program on the service's machine, on the Claude plan you signed it in to | Uses up the plan's limits |

- The limit in dollars is held to the prices you enter. A model with 0 and 0 is taken to cost nothing. A limit of 0 is no limit. A model of a hosted API without a price cannot be picked.
- Only Anthropic's API takes batches here. The others answer one request at a time, so their work is done in turns of up to ten minutes between the other books' steps. Every answer is stored as it comes, and the next turn goes on from there.
- A server of your own must take a prompt of about 16,000 tokens. Ollama's default context is less: set `OLLAMA_CONTEXT_LENGTH`. A prompt that was cut short is found by its token count and not used, unless the cut is small.
- Keys stand in `/var/lib/ttrpg-extract/connections.json`, which only the service can read, and not in the data folder, which is shared. A key is never shown again. It goes only to the address it was entered for: with another address it has to be entered again. It is not sent over plain `http` outside the home network. The page itself is plain HTTP, so a key typed into it crosses your own network unencrypted.

For Claude Code, install the program as the service's user and sign it in there once:

```bash
runuser -u ttrpg -- env HOME=/home/ttrpg bash -c 'curl -fsSL https://claude.ai/install.sh | bash'
runuser -u ttrpg -- env HOME=/home/ttrpg /home/ttrpg/.local/bin/claude
```

This program never asks for that sign-in and never reads it; it runs `claude -p` with no tools. Anthropic's documentation points services to an API key, forbids other programs to collect a plan's sign-in, and does not say whether a service you run for yourself alone may use your plan. Whether it suits your plan's terms is yours to judge. Nothing uses it until you add it and pick it.

### Bring books already made

Copy the book folders of an existing data directory into `/srv/ttrpg/data` before the first start, and their PDFs into the inbox under the file names they were extracted from. A book is recognised by that name, its page count, and its title, and is not extracted again: its tags and rulings stand. Send the folders first and the PDFs after, or the service extracts a book whose folder is not there yet. Files copied as root need their owner set: `chown -R 101000:101000 /srv/ttrpg/data` on the host. A PDF stored under two names is recognised as neither; name the one meant under `[aliases]` in the settings.

### When a book waits

| The page says | What to do |
|---------------|------------|
| `REFUSED: ... hold text that repeats on half the pages` | Rule on each line in the book's profile (README, "Per-page overrides"). The stage runs again when the profile changes. |
| a stage stopped after 3 tries | Read `/srv/ttrpg/data/_service/logs/<book>/<stage>.txt`, then run `serve --once --retry` by hand with the service stopped. |
| a batch is out | Nothing: it is asked about on every pass. |

## Extraction without the container

1. Install the tool there:

    ```bash
    python3 -m venv .venv && .venv/bin/pip install -e ".[extract,dev]"
    ```

2. Check that PyTorch sees the card. On `False`, install the CUDA build of PyTorch that matches the driver (pytorch.org install selector) and check again:

    ```bash
    .venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
    ```

3. Set a data directory on that machine, outside the repository, and extract:

    ```bash
    export TTRPG_EXTRACT_DATA=/srv/ttrpg-data
    ```

    ```bash
    .venv/bin/ttrpg-extract extract --book newbook /srv/books/newbook.pdf --device cuda
    ```

4. Work on that machine, or copy `<data>/newbook/` to the one you work on; every later stage reads only the data directory.

- `extract --device cuda` refuses when PyTorch has no CUDA, instead of letting Docling fall back to the CPU, and writes the device and host to `<book>/extraction-run.json`.
- Use `--device cpu` while the card is serving a model.

## Model endpoints with llama.cpp

`tag-local` calls two routes, `GET /v1/models` and `POST /v1/chat/completions`, and sends the tool's input schema as `response_format` json_schema. llama.cpp's `llama-server` is the server this guide sets up (Q7 covers others).

### Context size

- Size each slot's context from the largest page, not the mean. `requests` prints `largest_user_chars`; D61 measured 9,594,456 input tokens over 1,735 requests, about 5,500 a request on average.
- With the default output cap of 8,000 tokens, 16k per slot is the starting point. `llama-server` divides `--ctx-size` across `--parallel` slots (Q8), so `--parallel 2` needs `--ctx-size 32768`.
- Pass the per-slot context to `tag-local --context N`; it refuses before sending when the largest page may not fit.
- A response whose prompt token count is too low for the characters sent is an error row (`prompt truncated` or `prompt likely truncated`); the fix is more context. The gates catch a cut of about a quarter of the prompt or more, not a smaller one (Gotchas).

### Build

On a machine with both, one build serves an integrated GPU through Vulkan and an NVIDIA card through CUDA (Q9):

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
```

```bash
cmake -B build -DGGML_VULKAN=ON -DGGML_CUDA=ON && cmake --build build --config Release -j
```

```bash
build/bin/llama-server --list-devices
```

On a Jetson (Q5):

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 && cmake --build build --config Release -j 4
```

### Serve

- The same `--alias` on every server of one model; it is the `--model` name given to `tag-local`.
- Bind to the LAN address only, and run without verbose or prompt logging: every request carries book text.
- Device names come from `--list-devices` on that machine; the names below are placeholders.
- Pick an instruction-tuned model that follows JSON schemas.

An integrated GPU, with a model a small card cannot hold (the addresses are examples):

```bash
build/bin/llama-server -m models/MODEL-14B-Q4_K_M.gguf --alias m14 --device Vulkan0 -ngl 99 --ctx-size 32768 --parallel 2 --host 192.0.2.10 --port 8080
```

A small card and a Jetson, with one model small enough for both:

```bash
build/bin/llama-server -m models/MODEL-4B-Q4_K_M.gguf --alias m4 --device CUDA0 -ngl 99 --ctx-size 16384 --parallel 1 --host 192.0.2.10 --port 8081
```

```bash
build/bin/llama-server -m models/MODEL-4B-Q4_K_M.gguf --alias m4 -ngl 99 --ctx-size 16384 --parallel 1 --host 192.0.2.20 --port 8080
```

Check each endpoint:

```bash
curl http://192.0.2.10:8080/v1/models
```

## Running `tag-local`

```bash
ttrpg-extract tag-local --book BOOK --canon canon/BOOK.yaml --model m4 --endpoint http://192.0.2.10:8081/v1 --endpoint http://192.0.2.20:8080/v1 --context 16384 --yes-send
```

- It asks the requests already stored by `requests`; `--canon`, `--pages`, and `--draw` ask only those pages, and without them it asks every stored request. Running `requests --canon` instead would replace the whole-book requests file and orphan the batch that answers it.
- Without `--yes-send` it prints the size of the run and sends nothing.
- `--workers` is the number of requests in flight per endpoint; match it to that server's `--parallel`.
- Responses are appended to `<data>/<book>/tags/<version>/local/<run>/raw.jsonl` as they arrive. Running the same command again asks only for pages without a usable response.
- An endpoint that refuses connections is dropped for the rest of the run and its pages go to the others. A page that takes longer than `--timeout` is an error row and its endpoint stays in use.
- At the end it prints the run's verified counts beside those of the collected batch for the same requests, when there is one.
- `build --book BOOK --local-run m4` verifies, stitches and gates from that run and prints the report. It writes no index and no ledger: those stay the batch's.

## Judging a local model

A model locates block ids and quotes, and `verify.py` drops every claim that does not check out, so a weak model costs coverage, not correctness. D61 tagged four whole books on the cheapest batch tier for under a dollar; the gain from local runs is control and runs without spend approval, not money.

1. For a book with a collected whole-book batch, run `tag-local --canon` with each candidate model.
2. Compare the two lines `tag-local` prints: pages failed, claims kept of claims made, drops by reason.
3. Read a sample of entries against the page before a local run informs any decision.

## Fine-tuning experiment

The question is whether a small model trained on this task tags as well as the batch tier it would replace. The tool supplies the data and the measurement; training happens in an external tool (Unsloth, axolotl, LLaMA-Factory, Q12).

### Data

```bash
ttrpg-extract train-export --book BOOK --exclude-canon canon/BOOK.yaml
```

- It writes `<data>/<book>/train/<version>/batch.jsonl`, one example per page in the chat shape `{"messages": [system, user, assistant]}`, and a manifest beside it naming the extraction, the prompt version, the request digest, and what was left out by reason.
- An example is made only from a response that verified with no claim dropped; the system text and page are exactly what `tag-local` sends, so the trained model is tested on the prompt it learned.
- `--exclude-canon` and `--exclude-pages` hold pages out for evaluation; `--local-run NAME` takes a local run's responses instead of the batch's.
- A change of prompt version or extraction makes the examples stale; the manifest says which they were made from.

### Limits of the data

- The batch answers are D61's first pass on the cheapest tier, which leaves 18% to 65% of capturable body blocks in no entry. A model trained on them learns their omissions and at best matches them. Answers from a stronger tier on the training pages would make a better teacher; that run is a spend decision.
- Pages held out of one book still share its layout and vocabulary with its training pages, and the passage window puts a held-out page's text into its neighbours' requests as context. A book that contributed no examples is the stronger test.
- Leaving out every page that lost a claim to verification leaves out the hardest pages, so the examples are easier than the task.
- The answers are written in the schema's property order, the order a server decoding under the schema emits them in; stored responses are kept with sorted keys.

### Measurement

1. Train an adapter, merge it, convert it to GGUF, and serve it with `llama-server --alias` under a new name.
2. Run `tag-local --canon` on the held-out canon pages with that alias.
3. Compare its line with the batch line `tag-local` prints, and read a sample of its entries against the page.

### Where it can train

- Sequences are long: about 5,500 input tokens a page on average plus the answer. 4 GB is near the published floor for 4-bit LoRA on a 3B model at short sequence lengths, so a run on such a card at these lengths may not fit (Q11).
- An integrated Radeon GPU cannot train while PyTorch lacks ROCm support for it (Q1); a Jetson's shared memory is slower still (Q11).
- A larger card in the `train` container, or a rented GPU, is the likely path. A rented GPU sends book text to a third party, which is for whoever holds the books' licence to decide.

### Keeping it private

- Examples, adapters, merged weights, and GGUF files all hold book text: keep them under the data directory, never in this repository, and never publish them.

## Open Questions

Each item is unconfirmed until the probe or a run named in it settles it.

- Q1: PyTorch on ROCm has not supported recent integrated Radeon GPUs by AMD's earlier statement, so Docling cannot use them; later ROCm 7.x releases may change this. Settle with the ROCm compatibility matrix for the installed release.
- Q2: llama.cpp's Vulkan backend runs on an integrated Radeon GPU and can address most of the system's memory; speed on a 14B or larger model is bounded by memory bandwidth to a few tokens a second. Settle with `vulkaninfo --summary` and a timed `llama-bench`.
- Q3: Docling's layout and table models fit in 4 GB. Settle with one `extract --pages` pilot. Settled by reading the sources: PyTorch 2.15's CUDA 13.2 builds include Turing (sm_75), and ONNX Runtime 1.32's GPU build is for CUDA 13 too, so one set of libraries serves both. How fast OCR is on a small card is not measured.
- Q4: The model sizes per device assume 4-bit weights plus a 16k KV cache. Settle by loading the model with `llama-server` and reading its memory report.
- Q5: Docling on a Jetson would need NVIDIA's JetPack PyTorch wheels and ARM builds of its dependencies, which is why extraction is not planned there. Community reports tie some llama.cpp allocation failures to particular L4T point releases and say JetPack 7.x needs a source build against its own CUDA. Settle with `/etc/nv_tegra_release` and the NVIDIA developer forums for that release.
- Q6: Neither llama.cpp nor Docling has an XDNA 2 backend.
- Q7: Ollama and vLLM serve the same two routes, but whether each enforces `response_format` json_schema, and whether Ollama truncates an over-long prompt instead of refusing it, is not checked. Recent llama.cpp refuses an over-long prompt with HTTP 400.
- Q8: `llama-server` splits `--ctx-size` evenly across `--parallel` slots.
- Q9: One llama.cpp build with both `GGML_VULKAN` and `GGML_CUDA` serves either device through `--device`. Settle with `--list-devices`; if the combined build fails, build twice into separate directories.
- Q10: The `devN` syntax, the device list (`nvidia-caps` nodes may also be needed), the group ids, and the need to create `/dev/nvidia-uvm` at boot come from community guides, not from Proxmox documentation. Settle with the `pct` manual for the installed Proxmox version and the host's `ls -l` output.
- Q11: Unsloth publishes about 3.5 GB as the floor for 4-bit LoRA on a 3B model, before long sequences; nothing found tests a 4 GB card at 6k to 10k tokens. Settle with a one-step training run at the real sequence length.
- Q12: The chat `messages` shape is read directly by the training tools named. Settle with the chosen tool's dataset documentation.
- Q13: A privileged container is reported as the reliable path for an integrated Radeon GPU under Vulkan; an unprivileged one with the right `render` group id may also work.
- Q14: llama.cpp's json_schema grammar emits object properties in the order the schema lists them, which is why examples are written in that order. Settle by reading one `tag-local` raw row's key order.
- Q15: A card in an external dock has to have power before the host boots, and a dock that loses power takes the card from every container until a restart. Settle with `lspci -vv` (link width and speed) and one restart with the dock off.
