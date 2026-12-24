"""Inference-only specialization for the single default Qwen3 LoRA adapter."""
import torch


class FixedAdapter(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer.get_base_layer()
        a, b = layer.lora_A['default'], layer.lora_B['default']
        if (layer.merged or layer.disable_adapters or list(layer.active_adapters) != ['default']
                or getattr(self.base.weight, 'quant_type', None) != 'nf4'
                or layer.use_dora.get('default', False)
                or a.bias is not None or b.bias is not None):
            raise ValueError('Expected active, unmerged, bias-free NF4 LoRA')
        self.A, self.B = a.weight, b.weight
        self.scale = float(layer.scaling['default'])

    def forward(self, x):
        y = self.base(x)
        h = torch.nn.functional.linear(x.reshape(-1, x.shape[-1]).to(self.A.dtype), self.A)
        z = torch.addmm(y.reshape(-1, y.shape[-1]).to(h.dtype), h, self.B.t(), alpha=self.scale)
        return z.view_as(y).to(y.dtype)


def optimize_nf4(peft_model):
    """Mutate a freshly loaded inference copy. Reload PEFT to switch adapters."""
    model = peft_model.get_base_model()
    targets = [(k, m) for k, m in model.named_modules() if hasattr(m, 'lora_A')]
    if not getattr(model, 'is_loaded_in_4bit', False) or len(targets) != 196:
        raise ValueError('Expected Qwen3-1.7B with 196 NF4 adapter projections')
    replacements = [(k, FixedAdapter(m)) for k, m in targets]
    for key, layer in replacements:
        parent, attr = key.rsplit('.', 1)
        setattr(model.get_submodule(parent), attr, layer)
    return model.eval()
