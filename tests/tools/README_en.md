# tests/tools

Host-side tools shared by the operator tests / `msprof` collection scripts. Do not put them in `tests/utils/`: that is the unit tests and pytest fixtures of `mindiesd.utils` (`from utils.utils...`).

| File | Purpose |
|------|------|
| `select_npu_device.py` | Parses `npu-smi info` and prints the physical NPU ID for `--device-id` |

Card selection order: first select a card with no running task (process count 0; if multiple, the one with the smallest HBM). When no idle card exists, select the card with NPU Util of 0 and the smallest HBM, and print `没有选到没有任务的卡，选了 NPU x` (no task-free card was found; NPU x was selected) on the terminal. If there is still no card with Util=0, select the smallest HBM among the remaining cards, printing the same note. With `--format=id`, the stdout contains only the card ID, and the note goes to stderr.

```bash
python3 tests/tools/select_npu_device.py --format=report
python3 tests/tools/select_npu_device.py --format=id
```

Do not set `ASCEND_RT_VISIBLE_DEVICES` (incompatible with `msprof` / `msprof op`).
