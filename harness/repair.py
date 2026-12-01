#!/usr/bin/env python3
"""Load the real `tolerant_load_json_dict` with `json_repair` available.

`json_repair` is not installed on the Windows host, so this module is meant to
run inside the container where the wheel from `vendor/` has been installed:

    PYTHONPATH=/w/.pydeps:/w/harness python3 harness/gen_repair.py \
        --out tests/golden --count 200

The extracted function is the upstream code; only its module-level plumbing
(`json`, `json_repair`, `logger`) is injected.
"""

from __future__ import annotations

import json
import logging
import re
import types

import json_repair

from pyref import PY_ROOT, _exec_defs


class RepairReference:
    def __init__(self) -> None:
        self.module = types.ModuleType("repair_reference")
        ns = self.module.__dict__
        ns["json"] = json
        ns["json_repair"] = json_repair
        ns["logger"] = logging.getLogger("lightrag")
        ns["re"] = re
        _exec_defs(
            PY_ROOT / "lightrag" / "utils.py",
            {
                "_CODE_FENCE_OPEN_PATTERN",
                "strip_markdown_code_fence",
                "_first_structural_opener",
                "_first_balanced_object_slice",
                "tolerant_load_json_dict",
            },
            ns,
        )

    def load(self, text: str) -> dict:
        return self.module.tolerant_load_json_dict(text)
