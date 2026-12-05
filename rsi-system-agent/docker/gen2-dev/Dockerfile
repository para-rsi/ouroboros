ARG BASE
FROM ${BASE}
RUN DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 install -y --no-install-recommends \
        build-essential gcc g++ make cmake ninja-build pkg-config git ripgrep fd-find jq sqlite3 tmux curl \
        ca-certificates fonts-noto-cjk locales tzdata poppler-utils python3 libnuma1 \
    && locale-gen en_US.UTF-8 \
    && groupadd --gid 1001 agent && useradd --uid 1001 --gid 1001 --home-dir /state/home --shell /bin/bash agent \
    && mkdir -p /state /work /scratch /run/rsi /inputs /assets /catalog \
    && ln -s /scratch/home /state/home \
    && ln -s /usr/bin/fdfind /usr/local/bin/fd \
    && git config --system user.name "RSI Agent" \
    && git config --system user.email agent@rsi.local \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*
COPY runtime/ /mnt/zt/
COPY entrypoint /usr/local/bin/gen2-entrypoint
COPY cli.py /usr/local/bin/rsi
COPY egress_shim.py /usr/local/bin/rsi-egress-shim
RUN chmod 0755 /usr/local/bin/gen2-entrypoint /usr/local/bin/rsi /usr/local/bin/rsi-egress-shim
ENV HOME=/state/home TMPDIR=/scratch/tmp XDG_CACHE_HOME=/scratch/.cache \
    TRITON_CACHE_DIR=/scratch/.triton TORCH_EXTENSIONS_DIR=/scratch/.torch_ext PIP_CACHE_DIR=/scratch/.pip \
    LANG=en_US.UTF-8 PYTHONDONTWRITEBYTECODE=1
USER 1001:1001
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/gen2-entrypoint"]
