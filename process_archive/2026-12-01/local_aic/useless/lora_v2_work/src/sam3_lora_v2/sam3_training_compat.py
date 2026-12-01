"""Instance-only autograd compatibility for supplied SAM3 ViT MLP modules."""
import types


def install_trainable_vit_mlp(model):
    from sam3.model.vitdet import Mlp
    def forward(self,x):
        x=self.fc1(x);x=self.act(x);x=self.drop1(x);x=self.norm(x);return self.drop2(self.fc2(x))
    count=0
    for module in model.modules():
        if isinstance(module,Mlp):module.forward=types.MethodType(forward,module);count+=1
    if not count:raise RuntimeError('No SAM3 ViT Mlp modules found')
    return count
