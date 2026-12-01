import torch
from torch import nn

from sam3_lora_v2.runtime import direct_module_wrapper, disable_activation_checkpointing


class CheckpointedModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.use_act_checkpoint = True
        self.act_ckpt = True
        self.gradient_checkpointing = True
        self.child = nn.Linear(2, 2)


def test_disable_activation_checkpointing_clears_all_supported_flags():
    model = CheckpointedModule()
    changed = disable_activation_checkpointing(model)

    assert changed == {
        "act_ckpt": 1,
        "gradient_checkpointing": 1,
        "use_act_checkpoint": 1,
    }
    assert model.use_act_checkpoint is False
    assert model.act_ckpt is False
    assert model.gradient_checkpointing is False


def test_direct_module_wrapper_discards_checkpoint_control_keywords():
    module = nn.Linear(2, 2)
    inputs = torch.randn(3, 2)
    wrapped = direct_module_wrapper(module)

    assert torch.equal(
        wrapped(inputs, act_ckpt_enable=True, use_reentrant=False),
        module(inputs),
    )
