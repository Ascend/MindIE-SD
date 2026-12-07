# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Start a worker only after its process group has been durably registered by the scheduler."""

import os
import sys


def main():
    gate_fd, lock_fd = int(sys.argv[1]), int(sys.argv[2])
    permission = os.read(gate_fd, 1)
    os.close(gate_fd)
    if permission != b"1":
        raise SystemExit(1)  # Scheduler died before publishing the process group: launch nothing.
    os.set_inheritable(lock_fd, True)
    os.execvp(sys.argv[3], sys.argv[3:])


if __name__ == "__main__":
    raise SystemExit(main())
