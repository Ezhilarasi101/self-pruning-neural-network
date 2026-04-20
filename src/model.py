import torch
import torch.nn as nn
import torch.nn.functional as F

#Custom Prunable Layer
import torch
import torch.nn as nn
import torch.nn.functional as F

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))

        # 🔧 BETTER INITIALIZATION (slightly negative → mild pruning bias)
        self.gate_scores = nn.Parameter(
            torch.randn(out_features, in_features) * 0.1 - 1
        )

        self.temperature = 2.0  # 🔧 controlled sharpness

    def forward(self, x):
        # 🔧 Sharper sigmoid (not too aggressive)
        shift = -0.5   # pushes towards zero
        gates = torch.sigmoid(self.gate_scores * self.temperature + shift)

        # Apply pruning
        pruned_weight = self.weight * gates

        return F.linear(x, pruned_weight, self.bias)

#Network
class PrunableNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x