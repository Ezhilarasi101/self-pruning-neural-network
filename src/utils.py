import torch
from src.model import PrunableLinear

def get_gates(module):
    # MUST match model forward
    temperature = 3
    shift = -1.5
    return torch.sigmoid(module.gate_scores * temperature + shift)


# Sparsity loss
def compute_sparsity_loss(model):
    loss = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = get_gates(module)
            loss += torch.sum(gates)   # 🔥 REMOVE normalization

    return loss


# Sparsity %
def calculate_sparsity(model, threshold=0.05):
    total = 0
    pruned = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = get_gates(module)

            total += gates.numel()
            pruned += torch.sum(gates < threshold).item()

    return 100 * pruned / total


# Collect gates
def get_all_gates(model):
    all_gates = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = get_gates(module)
            all_gates.extend(gates.detach().cpu().numpy().flatten())

    return all_gates