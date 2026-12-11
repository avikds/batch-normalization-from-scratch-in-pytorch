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

