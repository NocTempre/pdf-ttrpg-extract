#!/usr/bin/env bash
# Set up `ttrpg-extract serve` inside a Debian or Ubuntu container (an unprivileged LXC is enough).
# Run as root from a checkout of this repository at /opt/ttrpg-extract. Safe to run again: it
# updates the program and leaves the settings, the key, and the data alone.
#
# It starts the service with the settings it finds. The example settings send nothing to a model.
set -euo pipefail

home=/opt/ttrpg-extract
data=/srv/ttrpg
etc=/etc/ttrpg-extract
uid=${TTRPG_UID:-1000}   # user 1000 here is user 101000 on the Proxmox host: the owner of a bind-mounted folder

[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
[ -f "$home/pyproject.toml" ] || { echo "put a checkout of the repository at $home first" >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null || command -v apt-get >/dev/null ||
    { echo "Python 3.12 or later is needed (Debian 13, Ubuntu 24.04)" >&2; exit 1; }

apt-get update -q
apt-get install -q -y --no-install-recommends python3 python3-venv libgl1 libglib2.0-0
python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "Python 3.12 or later is needed (Debian 13, Ubuntu 24.04)" >&2; exit 1; }

id ttrpg >/dev/null 2>&1 || useradd --uid "$uid" --create-home --shell /usr/sbin/nologin ttrpg
# The card's device nodes belong to these groups; a container without a card has no use for them.
for group in video render; do
    if getent group "$group" >/dev/null; then usermod -aG "$group" ttrpg; fi
done

[ -x "$home/.venv/bin/python" ] || python3 -m venv "$home/.venv"
"$home/.venv/bin/pip" install -q --upgrade pip
# With a card, OCR needs the other build of ONNX Runtime. The two share one folder, so the old one goes first.
card=no reader=ocr other=onnxruntime-gpu
if [ -e /dev/nvidia0 ]; then
    if nvidia-smi -L >/dev/null 2>&1; then
        card=yes reader=ocr-cuda other=onnxruntime
    else
        echo "An NVIDIA card is passed in and nvidia-smi does not answer here: install the host's driver version with --no-kernel-modules. Going on without the card." >&2
    fi
fi
if "$home/.venv/bin/pip" show -q "$other" 2>/dev/null; then "$home/.venv/bin/pip" uninstall -q -y onnxruntime onnxruntime-gpu; fi
"$home/.venv/bin/pip" install -q -c "$home/deploy/constraints.txt" -e "$home[extract,tag,$reader]"
# PyMuPDF asks for the processor's build of ONNX Runtime, for a part this tool does not use. Taken along, it would overwrite the card's.
"$home/.venv/bin/pip" install -q --no-deps -c "$home/deploy/constraints.txt" pymupdf

# The wiki build writes one TiddlyWiki file to open in a browser from TiddlyWiki's own empty file (BSD 3-clause), fetched once.
mkdir -p "$home/vendor"
[ -s "$home/vendor/tiddlywiki-empty.html" ] || "$home/.venv/bin/python" - "$home/vendor/tiddlywiki-empty.html" <<'PY' || echo "could not fetch TiddlyWiki's empty file: the wiki build writes its tiddlers file only" >&2
import os, sys, urllib.request
data = urllib.request.urlopen("https://tiddlywiki.com/empty.html", timeout=60).read()
if b'class="tiddlywiki-tiddler-store"' not in data:
    sys.exit("what came back is not an empty TiddlyWiki")
with open(sys.argv[1] + ".part", "wb") as fh:
    fh.write(data)
os.replace(sys.argv[1] + ".part", sys.argv[1])
PY

mkdir -p "$data/inbox" "$data/data" "$etc"
# Only the folders themselves: what is in a bind-mounted folder keeps its owner.
chown ttrpg:ttrpg "$data/inbox" "$data/data" || echo "could not take $data: on the host, chown the bind-mounted folder to $((100000 + uid))" >&2
[ -f "$etc/settings.toml" ] || cp "$home/deploy/settings.example.toml" "$etc/settings.toml"
# Sections that came after this machine's settings were written are added at the end, as the example has them.
for section in folders api panel; do
    grep -q "^\[$section\]" "$etc/settings.toml" || { echo; sed -n "/^\[$section\]/,/^$/p" "$home/deploy/settings.example.toml"; } >>"$etc/settings.toml"
done
# The web page can change the limit on spend, so it gets a password of its own.
if grep -q '^\[panel\]' "$etc/settings.toml" && ! grep -qE '^password *=' "$etc/settings.toml"; then
    sed -i "/^\[panel\]/a password = \"$(python3 -c 'import secrets; print(secrets.token_hex(6))')\"" "$etc/settings.toml"
fi
# The file may hold the API key: root writes it, the service reads it, nobody else.
chown root:ttrpg "$etc/settings.toml"
chmod 0640 "$etc/settings.toml"
if [ "$card" = yes ]; then
    # Both programs are made to work on the card, as the service's user, before the settings name it.
    if runuser -u ttrpg -- env HOME=/home/ttrpg "$home/.venv/bin/python" "$home/deploy/check_card.py"; then
        sed -i 's/^# *ocr_device = "cuda".*/ocr_device = "cuda"/' "$etc/settings.toml"
        grep -q '^ocr_device = "cuda"' "$etc/settings.toml" || echo "OCR stays off the card: set ocr_device = \"cuda\" in $etc/settings.toml to use it" >&2
    else
        echo "The card did not pass its check. Where the settings already say ocr_device = \"cuda\", OCR refuses until it does. Run the check again: $home/.venv/bin/python $home/deploy/check_card.py" >&2
    fi
fi
if [ -f "$etc/anthropic-api-key.txt" ]; then
    chown root:ttrpg "$etc/anthropic-api-key.txt"
    chmod 0640 "$etc/anthropic-api-key.txt"
fi

install -m 0644 "$home/deploy/ttrpg-extract.service" /etc/systemd/system/ttrpg-extract.service
systemctl daemon-reload
systemctl enable --quiet ttrpg-extract
systemctl restart ttrpg-extract

echo "running. Put PDFs in $data/inbox; open $data/data/index.html to see where each book stands."
port=$(sed -n 's/^port *= *\([0-9]*\).*/\1/p' "$etc/settings.toml" | head -1)
[ "${port:-0}" = 0 ] || echo "web page: http://$(hostname -I | cut -d' ' -f1):$port    password: $(sed -n 's/^password *= *"\(.*\)".*/\1/p' "$etc/settings.toml" | head -1)    (any user name)"
echo "log: journalctl -u ttrpg-extract -f    settings: $etc/settings.toml (then: systemctl restart ttrpg-extract)"
