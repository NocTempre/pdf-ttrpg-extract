#!/usr/bin/env bash
# Make the `ttrpg-extract` container on a Proxmox host and install the service in it, with the host's NVIDIA
# card if it has one. Run as root on the host; nothing needs to be given. It shows what it will do and asks.
#
#   create-container.sh [CTID] [DATA_FOLDER]
#
#   CTID          an unused container id (the next free one)
#   DATA_FOLDER   a folder on the host for the PDFs and everything made from them (/srv/ttrpg)
#
# Environment: STORAGE for the container's disk, TEMPLATES for its template, BRIDGE (vmbr0), CORES (8),
# MEMORY in MB (16384), DISK in GB (40), NVIDIA=no to leave the card out, DRIVER (the version put on a host that
# has none), REPO (the GitHub repository), ARCHIVE (a `git archive` tar.gz to install from instead of GitHub),
# YES=1 to be asked nothing.
#
# If the repository is private, the container makes a key of its own and shows the public half. Add it on
# GitHub under the repository's Settings > Deploy keys, without write access, and press Enter.
set -euo pipefail

say() { printf '%s\n' "$*"; }
stop() { printf '%s\n' "$*" >&2; exit 1; }
agree() {  # asked on the terminal, so it works when the script itself comes down a pipe
    [ "${YES:-}" = 1 ] && return 0
    local answer
    read -r -p "$1 [y/N] " answer </dev/tty || stop "there is no terminal to ask on; YES=1 answers yes"
    [[ $answer == [yY]* ]]
}
first_storage() {  # the one named $2 if it holds content of kind $1, or the first that does
    pvesm status --content "$1" | awk -v want="$2" 'NR > 1 && $3 == "active" { if (!any) any = $1; if ($1 == want) named = $1 } END { print named ? named : any }'
}

driver_version() { { nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || true; } | awk 'NR == 1 && /^[0-9]/'; }
driver_file() {  # NVIDIA's installer for version $1, kept on the host
    local file=/var/cache/ttrpg-extract/NVIDIA-Linux-x86_64-$1.run
    mkdir -p "${file%/*}"
    if [ ! -s "$file" ]; then
        curl -fL --progress-bar -o "$file.part" "https://download.nvidia.com/XFree86/Linux-x86_64/$1/${file##*/}" >&2
        mv "$file.part" "$file"
    fi
    sh "$file" --check >/dev/null || stop "$file is damaged; delete it and run this again"
    say "$file"
}

unfinished() { dpkg-query -W -f='${db:Status-Abbrev}|${Package}\n' 2>/dev/null | awk -F'|' '$1 !~ /^(ii|hi|rc|un|pn) ?$/ { print $2 }'; }
packaged_driver() {  # the distribution's own NVIDIA driver packages, whole or half installed
    dpkg-query -W -f='${db:Status-Abbrev}|${source:Package}|${Package}\n' 2>/dev/null | awk -F'|' '
        $1 !~ /^(rc|un|pn)/ && ($2 ~ /^nvidia-(graphics-drivers|open-gpu-kernel-modules|modprobe|persistenced|settings|xconfig|support)/ || $3 == "glx-alternative-nvidia") { print $3 }'
}
kernels() { dpkg-query -W -f='${db:Status-Abbrev}|${Package}\n' 'proxmox-kernel-*-pve*' 2>/dev/null | sed -n -E 's/^ii ?\|proxmox-kernel-(.*-pve)(-signed)?$/\1/p' | sort -uV; }
would() { LC_ALL=C apt-get -s "$@" 2>/dev/null | awk -v verb="$verb" '$1 ~ "^(" verb ")$" { print $2 }' | sort -u; }

clear_packages() {  # leaves the host with no half-installed package and no driver of the distribution's
    local old gone bad
    old=$(packaged_driver || true)
    bad=$(unfinished || true)
    if [ -z "$old" ]; then
        [ -z "$bad" ] || stop "Nothing was changed. These packages of the host are half installed: $(echo $bad). Finish them first (dpkg --configure -a), then run this again."
        return 0
    fi
    # Its module has to go before anything else: while it fails to build, no kernel package can be set up either.
    gone=$(verb='Remv|Purg' would purge $old || true)
    [ -n "$gone" ] || stop "Nothing was changed. apt could not say what removing the old driver would take with it; see: apt-get -s purge $(echo $old)"
    if grep -qE '^(proxmox|pve|qemu|lxc|ceph|zfs|corosync|libpve|grub|systemd|linux-image)' <<<"$gone"; then
        stop "Nothing was changed. Removing the old driver would also remove packages this host needs: $(echo $gone)"
    fi
    say ""
    say "The distribution's NVIDIA driver is on this host and does not run. It has to be removed first:"
    say "  $(echo $gone)"
    bad=$(grep -vxF "$gone" <<<"$bad" | xargs || true)
    [ -z "$bad" ] || say "Then these, left half installed, are finished: $bad"
    agree "Remove it?" || stop "Nothing was changed. NVIDIA=no makes the container without the card."
    DEBIAN_FRONTEND=noninteractive dpkg --purge $gone || stop "The old driver could not be removed; the lines above say why. Do not restart this host until 'dpkg --audit' prints nothing."
    DEBIAN_FRONTEND=noninteractive dpkg --configure -a || true
    bad=$(unfinished)
    [ -z "$bad" ] || stop "Still half installed: $(echo $bad). The lines above say why. Do not restart this host until 'dpkg --audit' prints nothing."
    say "The old driver is gone and no package is half installed."
}

add_packages() {  # installs these, and refuses when apt would bring or change a kernel with them
    local extra
    extra=$(verb=Inst would install --no-install-recommends "$@" | grep -E '^(proxmox-kernel|pve-kernel|linux-image|proxmox-default-kernel)' || true)
    [ -z "$extra" ] || { say "(not installed, since it would change this host's kernel: $*)"; return 1; }
    DEBIAN_FRONTEND=noninteractive apt-get install -q -y --no-install-recommends "$@"
}

install_host_driver() {
    local version=${DRIVER:-620.73.04} file running next kernel
    running=$(uname -r)
    say ""
    say "This host has an NVIDIA card ($slot) and no working NVIDIA driver (in use: ${bound:-none})."
    say "Installing driver $version builds a module for the installed kernels (DKMS) and turns nouveau and nova off."
    say "No kernel is installed or changed. Running guests go on. If nouveau or nova is in use now, the host has to be restarted once, by you."
    agree "Install it on this host?" || stop "Nothing was changed. NVIDIA=no makes the container without the card."
    if command -v mokutil >/dev/null && mokutil --sb-state 2>/dev/null | grep -qi 'enabled'; then
        stop "Secure Boot is on, and this host would refuse the unsigned module. Turn it off, or install a signed driver, and run this again."
    fi
    clear_packages
    apt-get update -q || say "(a package source could not be read; going on with the others)"
    add_packages "proxmox-headers-$running" dkms build-essential pkg-config ||
        stop "The tools that build the driver could not be installed; the lines above say why. If apt does not know proxmox-headers-$running, add the pve-no-subscription source (node > Updates > Repositories)."
    # The kernel the next start will use is often a newer one than the one running now.
    next=$(kernels | tail -1 || true)
    for kernel in $(kernels || true); do
        if [ "$kernel" != "$running" ] && [ "$kernel" = "$next" ]; then add_packages "proxmox-headers-$kernel" || true; fi
    done
    add_packages proxmox-default-headers || say "After a kernel update, install its proxmox-headers package too, or the driver is not built for it."
    file=$(driver_file "$version")
    printf 'blacklist %s\n' nouveau nova_core nova_drm >/etc/modprobe.d/ttrpg-no-nouveau.conf
    echo 'options nouveau modeset=0' >>/etc/modprobe.d/ttrpg-no-nouveau.conf
    update-initramfs -u -k all
    case $bound in nouveau|nova*)
        say ""; say "Restart this host, then run the same line again: it goes on from here."
        exit 0 ;;
    esac
    sh "$file" --silent --dkms || stop "The driver did not install; see /var/log/nvidia-installer.log. The host is as it was, without a driver."
    [ -n "$(driver_version)" ] || stop "The driver is installed and does not see the card; see dmesg. With an external dock, check that it has power."
    if [ -n "$next" ] && [ "$next" != "$running" ]; then
        dkms install "nvidia/$version" -k "$next" || true
        if [[ $(dkms status "nvidia/$version" -k "$next") == *installed* ]]; then
            say "The driver is also built for $next, the kernel of the next start."
        else
            say ""
            say "WARNING: the driver does not build for $next, the kernel of the next start. After a restart the container would not start."
            say "To keep the kernel that runs now: proxmox-boot-tool kernel pin $running"
        fi
    fi
}

find_card() {  # sets card, version
    card=no version='' slot='' bound=''
    [ "${NVIDIA:-}" = no ] && return 0
    slot=$(lspci -Dn | awk '!s && $2 ~ /^03/ && $3 ~ /^10de:/ { s = $1 } END { print s }')
    [ -n "$slot" ] || { say "No NVIDIA card is seen on this host; the container will use the processor."; return 0; }
    if [ -e "/sys/bus/pci/devices/$slot/driver" ]; then bound=$(basename "$(readlink -f "/sys/bus/pci/devices/$slot/driver")"); fi
    [ "$bound" != vfio-pci ] || stop "The NVIDIA card ($slot) is set aside for a virtual machine. Take it out of that VM, or run with NVIDIA=no."
    version=$(driver_version)
    if [ -z "$version" ]; then install_host_driver; version=$(driver_version); fi
    # PyTorch 2.15 and ONNX Runtime 1.32 are built for CUDA 13, which needs this driver or a later one.
    [ "${version%%.*}" -ge 580 ] || stop "This host's NVIDIA driver is $version; CUDA 13 needs 580 or later. Update it, or run with NVIDIA=no."
    card=yes
}

keep_nodes() {  # a container that is given a device node does not start when the node is missing
    cat >/etc/systemd/system/ttrpg-nvidia-nodes.service <<'UNIT'
[Unit]
Description=Make the NVIDIA device nodes before the guests start
Before=pve-guests.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/nvidia-smi -L
ExecStart=/usr/bin/nvidia-modprobe -u -c=0

[Install]
WantedBy=multi-user.target
UNIT
    systemctl daemon-reload
    systemctl enable --quiet --now ttrpg-nvidia-nodes.service
    for node in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm; do
        [ -e "$node" ] || stop "$node is missing on this host though the driver runs; see systemctl status ttrpg-nvidia-nodes"
    done
}

main() {
    local repo=${REPO:-NocTempre/pdf-ttrpg-extract} home=/opt/ttrpg-extract
    [ "$(id -u)" = 0 ] || stop "run as root on the Proxmox host"
    command -v pct >/dev/null || stop "pct is not here: this runs on the Proxmox host, not in a guest"
    local ctid=${1:-$(pvesh get /cluster/nextid | tr -dc 0-9)} data=${2:-/srv/ttrpg}
    case $ctid in ''|*[!0-9]*) stop "CTID is a number" ;; esac
    if pct status "$ctid" >/dev/null 2>&1 || qm status "$ctid" >/dev/null 2>&1; then stop "$ctid is taken by another guest"; fi
    [ -z "${ARCHIVE:-}" ] || [ -f "$ARCHIVE" ] || stop "no file at $ARCHIVE"

    local storage templates
    storage=${STORAGE:-$(first_storage rootdir local-lvm)}
    templates=${TEMPLATES:-$(first_storage vztmpl local)}
    [ -n "$storage" ] && [ -n "$templates" ] || stop "no active storage takes containers and templates; see pvesm status"
    find_card

    say ""
    say "A new container:"
    say "  id $ctid, ttrpg-extract, unprivileged, Debian 13, started with the host"
    say "  ${CORES:-8} cores, ${MEMORY:-16384} MB of memory, ${DISK:-40} GB on $storage, address by DHCP on ${BRIDGE:-vmbr0}"
    say "  books and output in $data on this host"
    if [ "$card" = yes ]; then
        say "  the NVIDIA card, with driver $version as on this host"
        say "On this host: a unit that makes the card's device nodes at every start (ttrpg-nvidia-nodes)."
    fi
    say "No other guest is touched. Nothing is sent to a paid model."
    agree "Make it?" || stop "Nothing was made."

    pveam update >/dev/null
    local template
    template=$(pveam available --section system | awk '$2 ~ /^debian-13-standard.*amd64/ {print $2}' | sort -V | tail -1)
    [ -n "$template" ] || stop "no Debian 13 template is offered; see pveam available"
    [[ $(pveam list "$templates") == *"$template"* ]] || pveam download "$templates" "$template"

    # User 1000 in the container is user 101000 here. Only the folders are given to it: what they hold keeps its owner.
    mkdir -p "$data/inbox" "$data/data"
    chown 101000:101000 "$data" "$data/inbox" "$data/data"

    pct create "$ctid" "$templates:vztmpl/$template" \
        --hostname ttrpg-extract --unprivileged 1 --features nesting=1 --onboot 1 \
        --cores "${CORES:-8}" --memory "${MEMORY:-16384}" --swap 2048 \
        --rootfs "$storage:${DISK:-40}" \
        --net0 "name=eth0,bridge=${BRIDGE:-vmbr0},ip=dhcp" \
        --mp0 "$data,mp=/srv/ttrpg"
    # shellcheck disable=SC2064  # the id is wanted as it is now
    trap "[ \$? = 0 ] || echo 'It stopped before the end. To start over: pct stop $ctid; pct destroy $ctid (the books in $data stay)' >&2" EXIT

    if [ "$card" = yes ]; then
        keep_nodes
        local n=0 node
        for node in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
            if [ -e "$node" ]; then pct set "$ctid" "--dev$n" "$node,gid=44"; n=$((n + 1)); fi
        done
    fi

    pct start "$ctid"
    run() { pct exec "$ctid" -- bash -euc "$1"; }
    for _ in $(seq 30); do run 'getent hosts github.com >/dev/null' 2>/dev/null && break; sleep 2; done
    run 'apt-get update -q && apt-get install -q -y --no-install-recommends git openssh-client ca-certificates kmod'

    if [ "$card" = yes ]; then
        # The host's module serves the container; its libraries have to be of the same version.
        local file
        file=$(driver_file "$version")
        pct push "$ctid" "$file" /root/nvidia-driver.run
        run 'sh /root/nvidia-driver.run --silent --no-kernel-modules && rm /root/nvidia-driver.run && nvidia-smi -L'
    fi

    if [ -n "${ARCHIVE:-}" ]; then
        pct push "$ctid" "$ARCHIVE" /root/ttrpg-extract.tar.gz
        run "mkdir -p $home && tar -xzf /root/ttrpg-extract.tar.gz -C $home"
    elif run "GIT_TERMINAL_PROMPT=0 git ls-remote -q https://github.com/$repo.git HEAD >/dev/null 2>&1"; then
        run "git clone -q https://github.com/$repo.git $home"
    else
        run 'mkdir -p -m 700 /root/.ssh; [ -f /root/.ssh/ttrpg_deploy ] || ssh-keygen -q -t ed25519 -N "" -C ttrpg-extract-node -f /root/.ssh/ttrpg_deploy'
        say ""; say "Add this key at https://github.com/$repo/settings/keys (leave write access off), then press Enter:"; say ""
        run 'cat /root/.ssh/ttrpg_deploy.pub'; say ""
        read -r _ </dev/tty
        run "export GIT_SSH_COMMAND='ssh -i /root/.ssh/ttrpg_deploy -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new'
             git clone -q git@github.com:$repo.git $home
             git -C $home config core.sshCommand \"\$GIT_SSH_COMMAND\""
    fi
    run "bash $home/deploy/install.sh"

    say ""
    say "Container $ctid is running at $(run 'hostname -I' | awk '{print $1}')."
    say "Put PDFs in $data/inbox on this host; $data/data/index.html says where each book stands."
    say "To get a shell in it: pct enter $ctid, on this host. No password is set; 'passwd' in that shell sets root's, for the web console."
    say "To update later: pct exec $ctid -- bash -c 'git -C $home pull -q && bash $home/deploy/install.sh'"
}

main "$@"
