import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import csv

from src.model import PrunableNet
from src.utils import calculate_sparsity, get_all_gates

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Dataset (same as train)
transform = transforms.ToTensor()

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform
)

testloader = DataLoader(testset, batch_size=64, shuffle=False)

# ---------------------------
# Accuracy Function
# ---------------------------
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


# ---------------------------
# MAIN EVALUATION
# ---------------------------
lambda_values = [5e-4, 1e-3, 5e-3, 1e-2]

results = []

os.makedirs("results/plots", exist_ok=True)

for lam in lambda_values:
    model_path = f"results/model_lambda_{lam}.pth"

    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        continue

    print(f"\n🔍 Evaluating model with lambda = {lam}")

    model = PrunableNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    # Accuracy
    acc = evaluate(model)

    # Sparsity
    sparsity = calculate_sparsity(model)

    print(f"Accuracy: {acc:.2f}%")
    print(f"Sparsity: {sparsity:.2f}%")

    # Gate Distribution Plot
    gates = get_all_gates(model)

    plt.figure()
    plt.hist(gates, bins=50)
    plt.title(f"Gate Distribution (λ={lam})")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")

    plot_path = f"results/plots/gate_distribution_{lam}.png"
    plt.savefig(plot_path)
    plt.close()

    results.append([lam, acc, sparsity])
import matplotlib.pyplot as plt

lambdas = [r[0] for r in results]
accuracies = [r[1] for r in results]
sparsities = [r[2] for r in results]

plt.figure()
plt.plot(sparsities, accuracies, marker='o')
plt.xlabel("Sparsity (%)")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs Sparsity Trade-off")

plt.savefig("results/plots/accuracy_vs_sparsity.png")
plt.close()

# ---------------------------
# SAVE FINAL RESULTS
# ---------------------------
os.makedirs("results/logs", exist_ok=True)

with open("results/logs/final_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Lambda", "Accuracy (%)", "Sparsity (%)"])
    writer.writerows(results)

print("\n✅ Evaluation complete. Check results folder.")