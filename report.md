# Self-Pruning Neural Network

## 1. Introduction

Deep neural networks often contain a large number of redundant parameters, making them computationally expensive and memory-intensive. Model pruning is a widely used technique to reduce this complexity by removing less important weights.

This project explores a **self-pruning neural network**, where pruning is not applied after training, but is learned dynamically during training using a gating mechanism.



## 2. Problem Statement

The objective is to design a neural network that:

* Learns to classify images (CIFAR-10)
* Simultaneously identifies and removes unnecessary weights
* Maintains a balance between **accuracy** and **model sparsity**



## 3. Proposed Method

### 3.1 Prunable Linear Layer

A custom layer `PrunableLinear` is implemented in place of the standard fully connected layer.

Each weight ( w ) is associated with a learnable **gate parameter** ( g ):

[g = \sigma(s)]

where:

* ( s ) = gate score (learnable parameter)
* ( \sigma ) = sigmoid function

The effective weight becomes:

[w' = w \cdot g]

* If ( g \approx 0 ) → weight is pruned
* If ( g \approx 1 ) → weight is retained



### 3.2 Network Architecture

The model consists of three fully connected prunable layers:

* Input: ( 32 \times 32 \times 3 = 3072 )
* Hidden Layer 1: 512 neurons
* Hidden Layer 2: 256 neurons
* Output Layer: 10 classes

Activation function: ReLU

---

### 3.3 Loss Function

The total loss is defined as:

[
\text{Total Loss} = \text{CrossEntropyLoss} + \lambda \cdot \text{SparsityLoss}
]

Where:

* CrossEntropyLoss → classification performance
* SparsityLoss → encourages pruning

---

### 3.4 Sparsity Loss (L1 Regularization)

[
\text{SparsityLoss} = \sum |g|
]

Since gate values are in the range [0,1], this simplifies to:

[
\text{SparsityLoss} = \sum g
]

L1 regularization pushes gate values toward zero, promoting sparsity.

---

### 3.5 Training Algorithm

**Algorithm: Self-Pruning Training**

1. Initialize weights and gate scores
2. For each epoch:

   * Forward pass:

     * Compute gated weights
     * Perform classification
   * Compute losses:

     * Classification loss
     * Sparsity loss
   * Combine losses:

     * ( L = L_{CE} + \lambda \cdot L_{sparsity} )
   * Backpropagation:

     * Update weights and gate scores
3. After training:

   * Evaluate accuracy
   * Compute sparsity

---

## 4. Experimental Setup

* Dataset: CIFAR-10
* Optimizer: Adam
* Learning Rate: 0.001
* Batch Size: 64
* Epochs: 5
* Device: CUDA (GPU)

---

## 5. Results

| Lambda | Accuracy (%) | Sparsity (%) |
| ------ | ------------ | ------------ |
| 0.0005 | 47.63        | 1.47         |
| 0.001  | 47.68        | 1.47         |
| 0.005  | 47.71        | 1.43         |
| 0.01   | 45.70        | 1.47         |

---

## 6. Gate Distribution

![Gate Distribution](results/plots/gate_distribution_0.01.png)

The histogram shows that most gate values remain in the mid-range rather than approaching zero.

---

## 7. Analysis

### 7.1 Accuracy

The model achieves stable accuracy (~45–48%) across all λ values, indicating effective learning of classification features.

---

### 7.2 Sparsity

The sparsity remains consistently low (~1.4%), indicating that:

* Very few weights are pruned
* The network behaves similarly to a dense model

---

### 7.3 Effect of Lambda

Increasing λ did not significantly impact sparsity. This suggests that:

* The sparsity loss is weak relative to classification loss
* The model prioritizes accuracy over pruning

---

## 8. Key Observations

* The pruning mechanism is correctly implemented
* However, it is not strong enough to influence training
* Gates remain around intermediate values (~0.4–0.6)

---

## 9. Challenges

During experimentation, two extreme behaviors were observed:

### Under-Pruning

* High accuracy (~47%)
* Very low sparsity (~1%)

### Over-Pruning (earlier experiments)

* Extremely high sparsity (~99%)
* Significant accuracy drop (~30–35%)

---

## 10. Insights

* Pruning is highly sensitive to regularization strength
* Weak regularization → no pruning
* Strong regularization → excessive pruning
* Achieving a balance requires careful tuning

---

## 11. Conclusion

This project successfully demonstrates the implementation of a **self-pruning neural network** using learnable gates and L1 regularization.

While the current configuration achieves strong classification performance, it highlights the challenge of inducing meaningful sparsity without degrading accuracy.

---

## 12. Future Work

* Tune λ to achieve balanced sparsity (20–50%)
* Improve gate transformation (temperature scaling)
* Apply pruning to convolutional layers
* Explore structured pruning techniques

---

## 13. Reproducibility

To reproduce results:

```bash
pip install torch torchvision matplotlib
python src/train.py
python src/evaluate.py
```

---

## 14. Final Takeaway

> The effectiveness of self-pruning lies not in maximizing sparsity, but in carefully balancing model efficiency and predictive performance.
