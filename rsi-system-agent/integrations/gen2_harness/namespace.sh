#!/bin/bash
# Runs in an unshared user, PID, mount and network namespace.
set -euo pipefail
root=$1 work=$2 state=$3 policy=$4 runtime=$5 gateway=$6 tools=$7
shift 7
root_gib=$1 root_inodes=$2 shm_gib=$3 cuda_visible=$4
shift 4

bind() {
    if [[ -d $1 ]]; then
        mkdir -p "$root/$2"
    elif [[ ! -e $root/$2 ]]; then
        mkdir -p "$(dirname -- "$root/$2")"
        touch "$root/$2"
    fi
    mount --bind "$1" "$root/$2"
    mount -o "remount,bind,$3,nosuid,nodev" "$root/$2"
}

mount --make-rprivate /
mount -t tmpfs -o "mode=0755,nosuid,nodev,size=${root_gib}G,nr_inodes=$root_inodes" tmpfs "$root"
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
gpu=0
while [[ $1 != -- ]]; do
    gpu=1
    device=${1##*/}
    touch "$root/dev/$device"
    mount --bind "$1" "$root/dev/$device"
    shift
done
shift
mkdir "$root/dev/shm"
mount -t tmpfs -o "mode=1777,nosuid,nodev,size=${shm_gib}G" tmpfs "$root/dev/shm"
if [[ $gpu == 1 ]]; then
    # CUDA sets cross-thread names through /proc/self/task/*/comm. Keep global entries and PID 1 read-only.
    mount -t proc -o nosuid,nodev,noexec proc "$root/proc"
    proc_globals=$(find "$root/proc" -mindepth 1 -maxdepth 1 ! -name '[0-9]*' \
        \( -type d -o -type f -perm /222 \) -printf '%f\n')
    while IFS= read -r entry; do
        path="$root/proc/$entry"
        mount --bind "$path" "$path"
        mount -o remount,bind,ro,nosuid,nodev,noexec "$path"
    done <<< $'1\n'"$proc_globals"
    if [[ -d $root/proc/driver/nvidia/gpus ]]; then
        mount -t tmpfs -o mode=0555,ro,nosuid,nodev,noexec tmpfs "$root/proc/driver/nvidia/gpus"
    fi
else
    mount -t proc -o ro,nosuid,nodev,noexec proc "$root/proc"
fi
printf 'root:x:0:0:Sandbox:/state/home:/bin/bash\n' > "$root/etc/passwd"
printf 'root:x:0:\n' > "$root/etc/group"
bind "$work" work rw
if [[ -n ${GEN2_SCRATCH_PATH:-} ]]; then
    bind "$GEN2_SCRATCH_PATH" scratch rw
fi
ln -s work "$root/out"
for home in home claude; do bind "$state/$home" "state/$home" rw; done
for home in codex pi; do bind "$state/$home/.agent-home" "state/$home" rw; done
bind "$policy" policy ro
bind "$runtime" namespace_runtime.py ro
if [[ $gateway != - ]]; then
    bind "$gateway" model.sock ro
    ip link set lo up
fi
if [[ $tools != - ]]; then
    bind "$tools" host-tools.sock ro
fi
while [[ $1 != -- ]]; do
    bind "$1" "$2" ro
    shift 2
done
shift
cuda_libs=
if [[ -d $root/cuda ]]; then cuda_libs=/cuda/lib64:/cuda/targets/x86_64-linux/lib; fi
nvidia_visible=void
if [[ -n $cuda_visible ]]; then nvidia_visible=$cuda_visible; fi

cd "$root"
exec /usr/sbin/chroot "$root" /usr/bin/setpriv --no-new-privs \
    --bounding-set=-all --inh-caps=-all --ambient-caps=-all /usr/bin/env -i \
PATH=/python-env/bin:/node/bin:/pi-runtime/node_modules/.bin:/runtime/bin:/usr/bin:/bin:/pi-runtime/bin \
    LANG=C.UTF-8 TZ=UTC TMPDIR=/tmp \
    HOME=/state/home CODEX_HOME=/state/codex CLAUDE_CONFIG_DIR=/state/claude \
    GEN2_ONLINE_TOOLS="${GEN2_ONLINE_TOOLS:-}" \
    PI_CODING_AGENT_DIR=/state/pi PI_OFFLINE=1 PI_TELEMETRY=0 \
    OMP_NUM_THREADS="${GEN2_CPU_THREADS:-1}" OPENBLAS_NUM_THREADS="${GEN2_CPU_THREADS:-1}" \
    MKL_NUM_THREADS="${GEN2_CPU_THREADS:-1}" \
    CUDA_VISIBLE_DEVICES="$cuda_visible" NVIDIA_VISIBLE_DEVICES="$nvidia_visible" LD_LIBRARY_PATH="$cuda_libs" \
    GEN2_PIN_CPU="${GEN2_PIN_CPU:-0}" \
    /usr/bin/python3 -I -B /namespace_runtime.py run "$@"
