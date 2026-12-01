"""Static preflight entry point; GPU phases are deliberately elsewhere."""

from pathlib import Path

from sam3_baseline_v1.constants import INPUT_SIZE, PROMPTS, SEED


def static_contract() -> dict[str, object]:
    return {"seed": SEED, "input_size": INPUT_SIZE, "prompts": list(PROMPTS)}


if __name__ == "__main__":
    print(static_contract())
