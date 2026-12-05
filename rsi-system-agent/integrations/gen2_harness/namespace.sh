#!/bin/bash
# Runs in an unshared user, PID, mount and network namespace.
set -euo pipefail
root=$1 work=$2 state=$3 policy=$4 runtime=$5 gateway=$6
shift 6

bind() {
    if [[ -d $1 ]]; then mkdir -p "$root/$2"; else touch "$root/$2"; fi
    mount --bind "$1" "$root/$2"
    mount -o "remount,bind,$3,nosuid,nodev" "$root/$2"
}

mount --make-rprivate /
mount -t tmpfs -o mode=0755,nosuid,nodev tmpfs "$root"
mkdir -p "$root"/{usr,dev,proc,etc,tmp}
chmod 1777 "$root/tmp"
for part in bin lib lib64; do
    bind "/usr/$part" "usr/$part" ro
    ln -s "usr/$part" "$root/$part"
done
for device in null zero urandom; do
    touch "$root/dev/$device"
    mount --bind "/dev/$device" "$root/dev/$device"
done
mount -t proc -o ro,nosuid,nodev,noexec proc "$root/proc"
printf 'root:x:0:0:Sandbox:/state/home:/bin/bash\n' > "$root/etc/passwd"
printf 'root:x:0:\n' > "$root/etc/group"
bind "$work" work rw
for home in home claude; do bind "$state/$home" "state/$home" rw; done
for home in codex pi; do bind "$state/$home/.agent-home" "state/$home" rw; done
bind "$policy" policy ro
bind "$runtime" namespace_runtime.py ro
if [[ $gateway != - ]]; then
    bind "$gateway" model.sock ro
    ip link set lo up
fi
while [[ $1 != -- ]]; do
    bind "$1" "$2" ro
    shift 2
done
shift

cd "$root"
exec /usr/sbin/chroot "$root" /usr/bin/setpriv --no-new-privs \
    --bounding-set=-all --inh-caps=-all --ambient-caps=-all /usr/bin/env -i \
PATH=/python-env/bin:/node/bin:/pi-runtime/node_modules/.bin:/runtime/bin:/usr/bin:/bin:/pi-runtime/bin \
    LANG=C.UTF-8 TZ=UTC TMPDIR=/tmp \
    HOME=/state/home CODEX_HOME=/state/codex CLAUDE_CONFIG_DIR=/state/claude \
    PI_CODING_AGENT_DIR=/state/pi PI_OFFLINE=1 PI_TELEMETRY=0 \
    CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void \
    /usr/bin/python3 -I -B /namespace_runtime.py run "$@"
