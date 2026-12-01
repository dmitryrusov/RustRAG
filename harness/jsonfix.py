#!/usr/bin/env python3
"""Load the shape helpers of `tolerant_load_json_dict` for A/B testing.

`tolerant_load_json_dict` itself calls `json_repair`, which is not installed in
this environment, so the full function cannot be compared here. The three
helpers it builds on are pure and are compared exactly:

* `strip_markdown_code_fence`
* `_first_structural_opener`
* `_first_balanced_object_slice`

The repair parser itself is pinned by unit tests derived from the upstream
docstring; repair-path parity is not measured by this harness.
"""

from __future__ import annotations

import re
import types

from pyref import PY_ROOT, _exec_defs


class JsonFixReference:
    def __init__(self) -> None:
        self.module = types.ModuleType("jsonfix_reference")
        ns = self.module.__dict__
        ns["re"] = re
        _exec_defs(
            PY_ROOT / "lightrag" / "utils.py",
            {
                "_CODE_FENCE_OPEN_PATTERN",
                "strip_markdown_code_fence",
                "_first_structural_opener",
                "_first_balanced_object_slice",
            },
            ns,
        )

    def shape(self, text: str) -> dict:
        opener, index = self.module._first_structural_opener(text)
        return {
            "text": text,
            "fence": self.module.strip_markdown_code_fence(text),
            "opener": opener,
            "index": index,
            "slice": self.module._first_balanced_object_slice(text),
        }
