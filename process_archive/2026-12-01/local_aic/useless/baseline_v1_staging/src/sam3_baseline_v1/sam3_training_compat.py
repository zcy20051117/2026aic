"""External compatibility shim for the supplied SAM3 inference-oriented MLP.

The server mirror's ``vitdet.Mlp.forward`` calls an inference-only fused helper
which explicitly rejects autograd.  We do not edit that mirror.  Before full
fine-tuning, this function replaces only each live model instance's bound
``forward`` with the mathematically standard ``Linear -> activation -> Linear``
path already represented by its modules and checkpoint parameters.
"""

from __future__ import annotations

import types


def install_trainable_vit_mlp(model: object) -> int:
    from sam3.model.vitdet import Mlp

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        return self.drop2(x)

    count = 0
    for module in model.modules():
        if isinstance(module, Mlp):
            module.forward = types.MethodType(forward, module)
            count += 1
    if count == 0:
        raise RuntimeError("no SAM3 ViT Mlp modules found for the required autograd compatibility shim")
    return count
