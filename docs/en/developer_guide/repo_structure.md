# Repository Structure

This document describes the repository structure, covering the top-level directories, the key modules under `mindiesd/`, the test architecture under `tests/`, the documentation architecture under `docs/`, and the key configuration files. It is intended for developers who need to understand how the code in this repository is organized and what each directory is responsible for.

## Top-Level Directory

| Directory | Purpose |
| ------ | ------ |
|mindiesd/| Core Python package with layer operators, compilation, cache, parallelism, and quantization modules |
|csrc/| C/C++ source code (Ascend C / triton operator implementations) |
|tests/| Test suite organized to mirror the `mindiesd/` hierarchy |
|examples/| Model inference examples (dummy_run, cache, service, wan) |
|docs/| Sphinx documentation source (bilingual: Chinese and English) |
|docker/| Development container and image definitions |
|build/| Build artifacts |
|benchmarks/| Performance benchmark data |
|pre-commit/| Supplementary pre-commit config (pyproject.toml, typos.toml) |

## mindiesd/ Key Modules

| Module | Description |
| ------ | ------ |
|layers/| External acceleration APIs (attn, moe, quant, and other layer implementations) |
|kernel/| Ascend high-performance kernel wrappers |
|cache/| Compute-via-storage (Attention Cache, DiT Cache) |
|parallelism/| Multi-card parallelism (CFG, USP, EPLB) |
|quantization/| Automatic quantization enablement |
|compilation/| torch.compile custom fusion passes |

## tests/ Test Architecture

| Subdirectory | Test Target |
| -------- | ---------- |
|tests/cache/| Cache module |
|tests/compilation/| Compilation module (including pattern tests) |
|tests/layers/| Layer module (including flash_attn tests) |
|tests/plugin/| Custom plugin operator accuracy |
|tests/quantization/| Quantization module |
|tests/eplb/| Dynamic expert load balancing |
|tests/UT/| CPU-friendly unit tests |
|tests/scripts/| Test helper scripts (coverage checking, etc.) |

Test entry points are documented in [test.md](test.md).

## docs/ Documentation Architecture

| Path | Description |
| ------ | ------ |
|[docs/zh/](../../../docs/zh/)| Chinese documentation |
|[docs/en/](../../../docs/en/)| English documentation |
|[docs/en/developer_guide/](../../../docs/en/developer_guide/)| Developer guide (this document's directory) |
|[docs/en/features/](../../../docs/en/features/)| Acceleration feature descriptions |
|[contributing.md](../../../contributing.md)| Contribution workflow and governance rules |

## Key Configuration Files

| File | Description |
| ------ | ------ |
| [setup.py](../../../setup.py) / [pyproject.toml](../../../pyproject.toml) | Python package build and distribution |
|[version.py](../../../version.py)| Version number definition |
|[requirements.txt](../../../requirements.txt)| Core dependencies |
|[requirements-test.txt](../../../requirements-test.txt)| Test dependencies |
|[requirements-lint.txt](../../../requirements-lint.txt)| Lint dependencies |
|[.pre-commit-config.yaml](../../../.pre-commit-config.yaml)| Pre-commit hook configuration |
|[.clang-format](../../../.clang-format)| C++ code formatting |
|[.coveragerc](../../../.coveragerc)| Coverage configuration |
|[.readthedocs.yaml](../../../.readthedocs.yaml)| Read the Docs build |
