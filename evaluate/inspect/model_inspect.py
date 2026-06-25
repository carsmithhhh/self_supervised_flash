import torch
import sys
sys.path.append('..')
from model import ConformerModel

def register_shape_hooks(model):
    hooks = []
    
    def make_hook(name):
        def hook(module, input, output):
            # Handle tuple outputs (e.g. Conformer returns (out, lengths))
            if isinstance(output, tuple):
                shapes = [o.shape if isinstance(o, torch.Tensor) else o for o in output]
                print(f"  {name:<60} → {shapes}")
            else:
                print(f"  {name:<60} → {output.shape}")
        return hook
    
    for name, module in model.named_modules():
        # Skip the top-level model and containers (their children will fire anyway)
        if module is model:
            continue
        if isinstance(module, (torch.nn.ModuleList, torch.nn.Sequential)):
            continue
        hooks.append(module.register_forward_hook(make_hook(name)))
    
    return hooks

def remove_hooks(hooks):
    for h in hooks:
        h.remove()

# --- instantiate and run ---
device = 'cpu'
model = ConformerModel(mae_masking_ratio=0.8).to(device)

hooks = register_shape_hooks(model)

B, C, L = 2, 1, 8000
x = torch.randn(B, C, L).to(device)

print("\n=== Forward pass shape trace ===\n")
with torch.no_grad():
    out, target, mask = model(x, mode='masked_reco')

remove_hooks(hooks)
print(f"\nFinal output shape: {out.shape}")

print("\n")
print("============== Checking where attention maps live ==============")
for name, module in model.conformer.named_modules():
    if 'attn' in name.lower() or 'attention' in name.lower():
        print(name, type(module))