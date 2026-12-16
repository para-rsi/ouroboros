#!/bin/bash
set -euo pipefail
root=$1 work=$2 state=$3 runtime=$4 gateway=$5
shift 5
bind() { [[ -d $1 ]] && mkdir -p "$root/$2" || { mkdir -p "$(dirname -- "$root/$2")"; touch "$root/$2"; }; mount --bind "$1" "$root/$2" && mount -o "remount,bind,$3,nosuid,nodev" "$root/$2"; }
mount --make-rprivate / && mount -t tmpfs -o "mode=0755,nosuid,nodev,size=2G" tmpfs "$root"
mkdir -p "$root"/{usr,dev,proc,etc,tmp,dev/shm} && chmod 1777 "$root/tmp" "$root/dev/shm"
for p in bin lib lib64; do bind "/usr/$p" "usr/$p" ro; ln -s "usr/$p" "$root/$p"; done
for d in null zero urandom; do touch "$root/dev/$d"; mount --bind "/dev/$d" "$root/dev/$d"; done
mount -t proc -o ro,nosuid,nodev,noexec proc "$root/proc"
printf 'root:x:0:0:Sandbox:/state/home:/bin/bash\n' > "$root/etc/passwd" && printf 'root:x:0:\n' > "$root/etc/group"
bind "$work" work rw && ln -s work "$root/out" && bind "$state/home" state/home rw && bind "$runtime" namespace_runtime.py ro
[[ $gateway != - ]] && { bind "$gateway" model.sock ro; ip link set lo up; }
while [[ $1 != -- ]]; do bind "$1" "$2" ro; shift 2; done; shift
cd "$root" && exec /usr/sbin/chroot "$root" /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all \
    /usr/bin/env -i PATH=/python-env/bin:/usr/bin:/bin LANG=C.UTF-8 TZ=UTC TMPDIR=/tmp HOME=/state/home /usr/bin/python3 -I -B /namespace_runtime.py run "$@"
