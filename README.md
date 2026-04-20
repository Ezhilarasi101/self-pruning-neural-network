# Self-Pruning Neural Network

## Overview

This project implements a **Self-Pruning Neural Network** that learns to remove unnecessary weights during training using a gating mechanism and L1 regularization.

Unlike traditional pruning methods that operate after training, this approach integrates pruning directly into the learning process, enabling the model to dynamically identify and suppress less important connections.



## Key Idea

Each weight in the network is associated with a learnable **gate parameter**:

* Gate value ≈ 1 → weight is important
* Gate value ≈ 0 → weight is pruned

The model learns these gates during training using **L1 regularization**, encouraging sparsity.

---

##  Architecture

* Input Layer: 3072 (CIFAR-10 images)
* Hidden Layer 1: 512 neurons (Prunable)
* Hidden Layer 2: 256 neurons (Prunable)
* Output Layer: 10 classes

Custom Layer:

* `PrunableLinear` → combines weights with learnable gates

---

##  Methodology

### 1. Gated Weights

Each weight is modified as:

```
w' = w × sigmoid(gate_score)
```

### 2. Loss Function

```
Total Loss = CrossEntropyLoss + λ × SparsityLoss
```

* CrossEntropy → classification performance
* SparsityLoss → encourages pruning

### 3. Sparsity Mechanism

* L1 penalty on gate values
* Drives unnecessary connections toward zero

---

##  Results

| Lambda | Accuracy (%) | Sparsity (%) |
| ------ | ------------ | ------------ |
| 0.0005 | 47.63        | 1.47         |
| 0.001  | 47.68        | 1.47         |
| 0.005  | 47.71        | 1.43         |
| 0.01   | 45.70        | 1.47         |

---

##  Gate Distribution

![Gate Distribution](results/plots/gate_distribution_0.01.png)

---

##  Observations

* The model achieves **stable accuracy (~45–48%)**
* Sparsity remains low (~1.4%), indicating minimal pruning
* Increasing λ had **limited impact on pruning behavior**

---

##  Key Insight

> Simply adding L1 regularization is not sufficient to induce meaningful sparsity. The pruning behavior is highly sensitive to regularization strength and gate dynamics.

---

##  Experiments & Findings

During experimentation, two extremes were observed:

### Under-Pruning

* High accuracy
* Very low sparsity

### Over-Pruning (earlier trials)

* Extremely high sparsity (~99%)
* Significant accuracy drop

 This highlights the need for a **balanced pruning strategy**

---

##  Conclusion

This project demonstrates:

* A working implementation of self-pruning networks
* The challenges of achieving effective sparsity
* The importance of balancing accuracy and model compression

---

## 🔮 Future Improvements

* Better tuning of λ for balanced pruning
* Temperature-scaled gates
* Structured pruning (channel/filter level)
* Extension to CNN architectures



##  Tech Stack

* Python
* PyTorch
* Torchvision
* Matplotlib


## ▶️ How to Run

### 1. Install dependencies

```bash
pip install torch torchvision matplotlib
```

### 2. Train the model

```bash
python src/train.py
```

### 3. Evaluate the model

```bash
python src/evaluate.py
```

---

## Project Structure

```
self-pruning-network/
│
├── src/
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── utils.py
│
├── results/
│   ├── plots/
│   ├── logs/
│
├── README.md
├── report.md
```



## Final Takeaway

> Effective pruning is not about removing the maximum number of weights, but about removing the *right* weights while preserving model performance.

## Author

Developed as part of an AI Engineering case study on **Self-Pruning Neural Networks**.
