# Image-to-text verification on one Ascend 950PR

[中文](README.zh.md) · [Issue #268](https://gitcode.com/Ascend/MindIE-SD/issues/268) · [Original submission !785](https://gitcode.com/Ascend/MindIE-SD/merge_requests/785) · [Original validation report](https://gitcode.com/Ascend/MindIE-SD/issues/268#tid-195866429)

This example sends a generated PNG to a vLLM-Omni service running the Thinker stage of Qwen2.5-Omni-3B. It checks image input and text output, not speech generation.

**Validation scope:** The original Ascend 950PR run used the official image rootfs with PRoot and temporary dependency adjustments because the DevEnv did not allow nested Docker. The native Docker commands below are a proposed reproduction path. The unmodified image and revised client have not been tested together on an NPU.

## 1. Prepare the client on the host

Use Python 3.10 or later on the host. Start at the repository root. The [local tests](test_verify_omni_image.py) require no Docker, model or NPU. They use a temporary loopback port to check the request, PNG and error handling, not model accuracy.

```bash
cd docker/omni/verification/issue-268
python3 -m venv "$HOME/.venvs/omni-268"
source "$HOME/.venvs/omni-268/bin/activate"
python -m pip install Pillow==12.2.0 requests==2.32.5
python test_verify_omni_image.py -v
```

## 2. Start the container on the host

Stay in the same directory on an x86_64 Linux host with Ascend Docker Runtime and a compatible driver. The historical MindIE-SD 3.1.0 release image includes CANN, torch_npu and vLLM-Omni. You do not need to build the base images on this branch.

- The tag says `py3.11`, but the original image contained Python 3.12.13. Check available tags in the [Ascend image registry](https://www.hiascend.com/developer/ascendhub/detail/7c3b1b7c5151469a98ac08b868dab45f) and verify the installed version. See [#267](https://gitcode.com/Ascend/MindIE-SD/issues/267). The historical results do not cover other versions.
- Set `MODEL_DIR` to the absolute path of a complete local copy of `Qwen/Qwen2.5-Omni-3B`. Use only a trusted model: the [single-NPU configuration](qwen2_5_omni_thinker_only.yaml) enables `trust_remote_code`, which can execute code from the model directory.
- The service has no authentication. Use Docker Engine 28.0.0 or later, or equivalent network isolation. Run only on a trusted, isolated test host. Do not use host networking or share a bridge with untrusted containers. Publishing to loopback does not isolate containers on the same bridge.

```bash
MODEL_DIR=/path/to/Qwen2.5-Omni-3B
IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/mindiesd:v3.1.0-A5-ubuntu22.04-py3.11
docker pull "$IMAGE"
docker run --rm -it --name omni-950pr --shm-size=1g \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    --mount "type=bind,src=$MODEL_DIR,dst=/models/Qwen2.5-Omni-3B,readonly" \
    --mount "type=bind,src=$PWD/qwen2_5_omni_thinker_only.yaml,dst=/opt/omni.yaml,readonly" \
    -p 127.0.0.1:8091:8091 "$IMAGE" bash
```

The tested device had no `/dev/devmm_svm`; do not copy that mount from other products. The command assumes the device mappings permit NPU access. If the runtime requires `--privileged=true`, use it only on an authorized, isolated host. It grants access to all host devices. The `devices: "0"` setting selects an inference device, not an access boundary.

## 3. Start the service inside the container

Check that NPU 0 is visible and verify component versions. Leave this terminal open while the service runs.

```bash
npu-smi info
python3 --version
python3 -m pip show mindiesd torch-npu vllm-omni
vllm serve /models/Qwen2.5-Omni-3B --served-model-name Qwen2.5-Omni-3B \
    --omni --host 0.0.0.0 --port 8091 --deploy-config /opt/omni.yaml
```

## 4. Verify an image request from the host

After `Application startup complete` appears, open a second host terminal and run the [client](verify_omni_image.py) from the repository root:

```bash
cd docker/omni/verification/issue-268
source "$HOME/.venvs/omni-268/bin/activate"
python verify_omni_image.py
```

The client checks `/health` and `/v1/models` before and after sending a 256 × 256 PNG to `/v1/chat/completions`. It exits with a nonzero status if the model is missing, any endpoint fails to return HTTP 200 or the response lacks non-empty text.

The client prints the elapsed time and answer. Manually confirm **a red square on the left and a blue circle on the right**. The wording may vary. A zero exit status does not establish semantic correctness. After testing, press Ctrl+C in the service terminal and exit the container.

## Historical results and known limitations

- Environment: Ubuntu 24.04.3, one Ascend 950PR (128 GB HBM), driver 25.7.rc1.10, CANN 9.1.0, MindIE-SD 3.1.0, torch 2.10.0+cpu, torch_npu 2.10.0.post4 and vLLM-Omni 0.28.0+cpu.
- All three endpoints returned HTTP 200. One image request took 3.90 seconds. HBM usage after startup was 61932 / 131072 MB. The response included `a red square on the left side and a blue circle on the right side`.
- Both original bounding boxes spanned 80 × 96 coordinate units. This revision uses 80 × 80 and sends requests directly with `requests`. The historical timing and response are not results for this revision.
- When all three stages shared one NPU, Thinker initialized but Talker profiling failed because the input K dimensions of `addmm` differed. This example omits Talker and Code2Wav.
