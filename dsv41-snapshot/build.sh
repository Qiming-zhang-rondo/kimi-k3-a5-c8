#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(dirname "$PWD")
base=$(cat "$root/swr-image")
test "$(docker image inspect -f '{{.Id}}' "$base")" = sha256:0cb377639f99e527f5ab3a02c990cf2090c58bc6e19d74d42d400f92c022213f
case "$1" in
p) repo=repo-3cbdc92;rev=3cbdc92;;
d) repo=repo-shared;rev=0fee543;;
*) exit 2;;
esac
test "$(cat "$root/$repo/.stage-revision")" = "$rev"
tag="${base%:*}:dsv41-ep8-$1-$rev-20261218-gpqa"
umask 077
mkdir -p ctx/mallm ctx/rs
cp -a plan serve pd_env.sh ctx/
cp -a "$root/arena-030" ctx/arena
for f in ascend_vllm tools pddeps pdenv experimental .stage-revision LICENSE;do cp -a "$root/$repo/$f" ctx/mallm/;done
if [[ "$1" == p ]];then cp -a "$root/route/v0.1.0/." ctx/rs/;fi
find ctx -type f \( -name '*.pyc' -o -name 'direct_url.json' \) -delete
if find ctx -type f \( -name '*.pem' -o -name '*.key' -o -name '*.safetensors' -o -name '*.log' -o -name '.netrc' -o -name '.env' \) |grep .;then exit 3;fi
if grep -rIlE 'BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY|ACCESSTOKEN:|github_pat_|ghp_[[:alnum:]]{36}' ctx;then exit 4;fi
chmod 755 ctx/serve
cat >ctx/Dockerfile <<DOCKER
FROM $base
LABEL org.opencontainers.image.revision=$rev
COPY mallm /mallm
COPY arena /arena
COPY rs /rs
COPY plan /opt/dsv41-plan
COPY pd_env.sh /pd_env.sh
COPY serve /usr/local/bin/dsv41-serve
WORKDIR /work
ENV DS_ROLE=$1
ENTRYPOINT ["/usr/local/bin/dsv41-serve"]
CMD ["$1"]
DOCKER
docker build --network none --pull=false -t "$tag" ctx
docker run --rm --network none --runtime runc "$tag" bash -ec 'test ! -e /dev/davinci0;test -s /mallm/experimental/dsv41_w2a8/libdsv41_pack.so;test -s /arena/OAT.xml;test ! -d /model || test ! -e /model/config.json;bash -n /pd_env.sh;bash -n /opt/dsv41-plan/start_${DS_ROLE}.sh;if test "$DS_ROLE" = p;then test -s /rs/deploy.sh;else test -s /mallm/ascend_vllm/patch/worker/dsv41_shared.py;ls /mallm/experimental/dsv41_w2a8/deepgemm/deep_gemm/_C*.so;fi'
echo "$tag" > tag
