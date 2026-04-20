import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import os

from src.model import PrunableNet
from src.utils import compute_sparsity_loss, calculate_sparsity, get_all_gates

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
# Dataset
transform = transforms.ToTensor()

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = DataLoader(testset, batch_size=64)

# Training function
def train_model(lambda_val, epochs=5):
    print(f"\n Training with lambda = {lambda_val}")

    model = PrunableNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        running_loss = 0
        current_lambda = lambda_val * (epoch + 1) / epochs

        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            ce_loss = criterion(outputs, labels)

            total_gates = 0
            for module in model.modules():
                if hasattr(module, "gate_scores"):
                    total_gates += module.gate_scores.numel()

            sparsity_loss = compute_sparsity_loss(model) / total_gates

            loss = ce_loss + current_lambda * sparsity_loss * 3

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {running_loss:.4f}")

    return model


#  Evaluation
def evaluate(model):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


# MAIN EXPERIMENT
lambda_values = [1e-5, 5e-5, 1e-4, 5e-4]

results = []

os.makedirs("results/plots", exist_ok=True)

for lam in lambda_values:
    model = train_model(lam)
    torch.save(model.state_dict(), f"results/model_lambda_{lam}.pth")
    acc = evaluate(model)
    sparsity = calculate_sparsity(model)

    print(f"Accuracy: {acc:.2f}%")
    print(f"Sparsity: {sparsity:.2f}%")

    # Plot gates
    gates = get_all_gates(model)

    plt.figure()
    plt.hist(gates, bins=50)
    plt.title(f"Gate Distribution (lambda={lam})")
    plt.savefig(f"results/plots/gate_distribution_{lam}.png")

    results.append((lam, acc, sparsity))


# Save results
with open("results/logs/results.txt", "w") as f:
    for lam, acc, sp in results:
        f.write(f"Lambda: {lam}, Accuracy: {acc:.2f}, Sparsity: {sp:.2f}\n")

print("\n✅ DONE. Check results folder.")