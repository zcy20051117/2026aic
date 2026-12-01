"""Write the frozen prompt protocol identity without loading the SAM3 model."""

from __future__ import annotations

import json

from sam3_lora_v2.provenance import prompt_protocol_manifest
from sam3_lora_v2.runtime import OUTPUT


def main() -> None:
    output_path = OUTPUT / "preflight" / "prompt_protocol.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = prompt_protocol_manifest()
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
