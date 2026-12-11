"""
Batch Normalization from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - bias_drift
import torch

def bias_drift(u, target, steps, lr, inside):
    """
    Demonstrate bias drift when mean normalization is excluded
    from the gradient computation.

    Args:
        u (torch.Tensor): 1-D input tensor.
        target (torch.Tensor): 1-D target tensor of the same length.
        steps (int): Number of gradient descent steps.
        lr (float): Learning rate.
        inside (bool): Whether the mean computation remains in the
            gradient graph.

    Returns:
        tuple: Two lists containing the bias values and loss values
            recorded at each optimization step.
    """
    # Initialize the learnable scalar bias.
    b = torch.zeros((), requires_grad=True)

    b_values = []
    losses = []

    for _ in range(steps):
        # Add the learnable bias to the input.
        x = u + b

        # Compute the mini-batch mean.
        mean = x.mean()

        # Detach the mean when normalization is outside
        # the gradient computation.
        if not inside:
            mean = mean.detach()

        # Normalize the input.
        x_hat = x - mean

        # Compute the mean squared error loss.
        loss = ((x_hat - target) ** 2).mean()

        # Compute the gradient with respect to b.
        loss.backward()

        # Update the bias using gradient descent.
        with torch.no_grad():
            b -= lr * b.grad

        # Clear the gradient before the next iteration.
        b.grad = None

        # Record the updated bias and the loss of this step.
        b_values.append(b.item())
        losses.append(loss.item())

    return b_values, losses

# Step 2 - batch_norm_forward
def batch_norm_forward(x, gamma, beta, eps=1e-5):
    """
    Apply the Batch Normalizing Transform to a mini-batch.

    Normalization is performed independently for each activation
    (column) across the mini-batch.

    Args:
        x (torch.Tensor): Input tensor of shape (m, d).
        gamma (torch.Tensor): Learnable scale parameter of shape (d,).
        beta (torch.Tensor): Learnable shift parameter of shape (d,).
        eps (float): Small constant for numerical stability.

    Returns:
        tuple:
            y (torch.Tensor): Normalized, scaled, and shifted output
                of shape (m, d).
            cache (tuple): Contains (xhat, mu, var), where:
                xhat: Normalized input of shape (m, d).
                mu: Mini-batch mean of shape (d,).
                var: Mini-batch variance of shape (d,).
    """
    # Compute the mini-batch mean for each activation.
    mu = x.mean(dim=0)

    # Compute the mini-batch variance using division by m.
    var = ((x - mu) ** 2).mean(dim=0)

    # Normalize each activation using the mini-batch statistics.
    xhat = (x - mu) / torch.sqrt(var + eps)

    # Apply the learnable scale and shift parameters.
    y = gamma * xhat + beta

    # Cache intermediate values for the backward pass.
    cache = (xhat, mu, var)

    return y, cache

