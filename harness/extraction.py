#!/usr/bin/env python3
"""Load the JSON-extraction record processor from `operate.py` for A/B testing.

`_process_json_extraction_result` is extracted by AST together with its helpers
and wired to the already-extracted `utils` functions. Two upstream dependencies
are replaced by stubs, both deliberately:

* `tolerant_load_json_dict` is not called at all — the driver passes `parsed`,
  so the JSON-recovery layer (built on `json_repair`) is out of scope;
* `repair_vlm_json_escape_damage_nested` becomes identity. Upstream repairs
  LaTeX `\\f`/`\\b` damage; the corpus avoids damaged escapes, so identity is
  equivalent here. The Rust port does not implement the repair either.

Everything the record rules depend on is the real code.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import types

from pyref import Legacy, PY_ROOT, _exec_defs


class ExtractionReference:
    def __init__(self, legacy: Legacy | None = None) -> None:
        self.legacy = legacy or Legacy()
        self.module = types.ModuleType("operate_extraction")
        ns = self.module.__dict__
        ns["defaultdict"] = collections.defaultdict
        ns["Any"] = object
        ns["logger"] = logging.getLogger("lightrag")
        ns["normalize_entity_name"] = self.legacy.normalize_entity_name
        ns["sanitize_and_normalize_extracted_text"] = (
            self.legacy.utils.sanitize_and_normalize_extracted_text
        )
        ns["remove_spaces_next_to_chinese"] = self.legacy.remove_spaces_next_to_chinese
        ns["DEFAULT_ENTITY_NAME_MAX_LENGTH"] = (
            self.legacy.constants.DEFAULT_ENTITY_NAME_MAX_LENGTH
        )
        ns["DEFAULT_ENTITY_NAME_MAX_BYTES"] = (
            self.legacy.constants.DEFAULT_ENTITY_NAME_MAX_BYTES
        )
        ns["repair_vlm_json_escape_damage_nested"] = lambda obj, context="": obj
        ns["_truncation_cause_suffix"] = lambda result: ""

        _exec_defs(
            PY_ROOT / "lightrag" / "operate.py",
            {
                "_RESERVED_ENTITY_TYPES",
                "_normalize_and_validate_entity_type",
                "_truncate_entity_identifier",
                "_finalize_extracted_identifier",
                "_json_extraction_field_text",
                "_process_json_extraction_result",
            },
            ns,
        )

    def process(self, parsed, chunk_key: str, timestamp: int, file_path: str):
        coro = self.module._process_json_extraction_result(
            "", chunk_key, timestamp, file_path, parsed=parsed
        )
        return asyncio.run(coro)
