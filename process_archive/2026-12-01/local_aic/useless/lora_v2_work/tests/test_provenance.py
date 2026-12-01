import hashlib

from sam3_lora_v2.prompt_protocol import PROMPT_CONFIG_PATH
from sam3_lora_v2.provenance import prompt_protocol_manifest


def test_prompt_manifest_records_hash_mode_and_exact_records():
    manifest = prompt_protocol_manifest()
    expected_hash = hashlib.sha256(PROMPT_CONFIG_PATH.read_bytes()).hexdigest()

    assert manifest["prompt_config_sha256"] == expected_hash
    assert manifest["prompt_config"] == "configs/prompt_config.yaml"
    assert manifest["text_prompt_execution"] == "one_batched_call_8_concepts"
    assert manifest["concept_count"] == 8
    assert [row["prompt"] for row in manifest["prompts"]] == [
        "background",
        "building",
        "road",
        "water",
        "barren land",
        "vegetation",
        "agricultural land",
        "vehicle",
    ]
    assert [row["official_id"] for row in manifest["prompts"]] == list(range(1, 9))
