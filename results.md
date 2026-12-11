# Results

```
[1] mean subtraction outside the gradient: b after 1, 10, 100 steps = 0.2, 2.0, 20.0; loss stays 4.500 -> 4.500
    inside the gradient: b after 100 steps = 0.0e+00, loss 4.500

[2] transform vs F.batch_norm: max |difference| 8.9e-16; xhat mean +8.7e-17, mean square 1.0000
    hand-written backward passes gradcheck: True

[3] running variance, moving average vs population estimate: 1.238 vs 1.222
    inference output is per example: True; scale * x + shift vs the layer in eval mode: max |difference| 1.2e-07

[4] BN(aWu) vs BN(Wu): (output difference, input-gradient ratio, weight-gradient ratio)
    a =  0.5: 0.0e+00, 1.000, 2.0000  (1/a = 2.0000)
    a =  5.0: 1.3e-15, 1.000, 0.2000  (1/a = 0.2000)
    a = 30.0: 1.3e-15, 1.000, 0.0333  (1/a = 0.0333)

[5] MNIST, binary images: 60000 train, 10000 test; 3 sigmoid layers of 100 units, mini-batches of 60, SGD at lr 0.1
    step            0    500   1000   1500   2000   2500   3000
    baseline    0.098  0.311  0.533  0.721  0.804  0.846  0.867
    bn          0.101  0.890  0.908  0.913  0.920  0.923  0.929
    baseline  sigmoid input (15th, 50th, 85th percentile): [+0.71, +0.76, +0.80]  [-0.24, +0.15, +0.59]  [-0.83, -0.16, +0.89]  [-0.85, -0.10, +0.99]
    bn        sigmoid input (15th, 50th, 85th percentile): [-1.00, -0.04, +0.95]  [-1.26, -0.08, +1.40]  [-1.27, -0.06, +1.44]  [-1.30, -0.10, +1.50]
    steps to 80% test accuracy: baseline 2000, bn 500; distribution shift per checkpoint: baseline 0.178, bn 0.056

[6] ReLU network, 1000 steps, test accuracy at 1x, 5x and 30x the base rate of 0.1:
    baseline  x1: 0.940   x5: 0.941   x30: diverged
    bn        x1: 0.949   x5: 0.958   x30: 0.953
```
