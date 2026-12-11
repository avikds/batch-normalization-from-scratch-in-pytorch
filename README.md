# Batch Normalization from Scratch in PyTorch

Ioffe and Szegedy's 2015 paper Batch Normalization, rebuilt in PyTorch. You start with the paper's argument for why normalization has to sit inside the gradient step: a bias that is normalized away outside the gradient keeps growing while the loss never moves. Then you write the Batch Normalizing Transform (mini-batch mean, mini-batch variance, normalize, scale and shift), derive its backward pass with the paper's chain rule and plug it into autograd. You turn it into a layer that works for fully connected and convolutional inputs, estimate the population statistics for inference, reduce the frozen transform to one scale and shift per activation, and measure the scale invariance that lets batch-normalized layers take larger learning rates. Last, you rerun the paper's MNIST experiment: a sigmoid network with three hidden layers of 100 units, trained with and without batch normalization, tracking test accuracy and the 15th, 50th and 85th percentiles of one sigmoid input over training, and a learning-rate study at 1, 5 and 30 times the base rate.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** bias_drift
- [x] **2.** batch_norm_forward
- [x] **3.** batch_norm_backward
- [x] **4.** BatchNorm
- [x] **5.** population_statistics
- [x] **6.** inference_transform
- [x] **7.** scale_invariance
- [x] **8.** load_mnist
- [x] **9.** MLP
- [x] **10.** train
- [x] **11.** compare_bn
- [x] **12.** learning_rate_study

---

Built on Deep-ML.
