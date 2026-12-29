# MindIE SD Docker

## 910B aarch64

`docker/Dockerfile_910b_aarch64.ubuntu` is based directly on the CI image definition in `MindIE-CI/env/version/Dockerfile.py311.arm._2.9.0`.

The main CI build chain is kept in place:

- `ubuntu:24.04`
- Python `3.11.4`
- CANN `9.0.0`
- `torch 2.9.0`
- matching `torch_npu`

The SD-specific changes are limited to:

- copying the `MindIE-SD` source tree into the image
- installing the workspace `requirements.txt`
- running `python3.11 -m build --wheel --no-isolation`
- exposing `/workspace/MindIE-SD` as the working directory

Build example:

```bash
cd MindIE-SD
docker build --network=host -f docker/Dockerfile_910b_aarch64.ubuntu -t mindiesd:910b-aarch64-head .
```

Run example:

```bash
docker run -itd \
  --name mindiesd-910b-test \
  --ipc=host \
  --device /dev/davinci0 \
  --device /dev/davinci1 \
  --device /dev/davinci2 \
  --device /dev/davinci3 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  mindiesd:910b-aarch64-head
```

>[!NOTE] Note
>
> The `--device` entries above list the NPUs the container needs; adjust them to the cards that actually exist on the host, and note that the mounts are read-only except the paths that must be writable. Add `--privileged=true` only when the host has no `ascend-docker-runtime` and the container cannot see the NPUs. Add `--net=host` only for cross-node distributed runs.

Run test:

```bash
docker exec -it mindiesd-910b-test bash -lc 'python3 -m pip install coverage && cd /workspace/MindIE-SD && python3 tests/scripts/run_suites.py --all'
```

## Omni images (Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server / 950PR&950DT products)

Prebuilt `mindiesd` images that integrate vLLM-Omni and MindIE-SD are documented in [`omni/OVERVIEW.zh.md`](omni/OVERVIEW.zh.md) (Chinese) and [`omni/OVERVIEW.md`](omni/OVERVIEW.md) (English), covering image tags, build and run commands per platform (Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server / 950PR&950DT products), plus an in-container basic verification flow and known limitations for the 950PR&950DT products.

See [`supported_tags.md`](supported_tags.md) for released image tags.
