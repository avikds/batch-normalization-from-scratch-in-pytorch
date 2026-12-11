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

# Step 3 - batch_norm_backward
def batch_norm_backward(dy, x, gamma, cache, eps=1e-5):
    """
    Compute the backward pass of the Batch Normalizing Transform
    using the chain rule.

    Args:
        dy (torch.Tensor): Gradient of the loss with respect to y,
            of shape (m, d).
        x (torch.Tensor): Original input tensor, of shape (m, d).
        gamma (torch.Tensor): Learnable scale parameter,
            of shape (d,).
        cache (tuple): Contains (xhat, mu, var) from the forward pass.
        eps (float): Small constant for numerical stability.

    Returns:
        tuple:
            dx (torch.Tensor): Gradient with respect to x, shape (m, d).
            dgamma (torch.Tensor): Gradient with respect to gamma,
                shape (d,).
            dbeta (torch.Tensor): Gradient with respect to beta,
                shape (d,).
    """
    # Retrieve cached values from the forward pass.
    xhat, mu, var = cache

    # Number of examples in the mini-batch.
    m = x.shape[0]

    # Compute the centered input.
    centered = x - mu

    # Calculate the inverse standard deviation.
    inv_std = torch.rsqrt(var + eps)

    # Gradient with respect to the normalized input.
    dxhat = dy * gamma

    # Gradient with respect to the mini-batch variance.
    dvar = (
        dxhat * centered * (-0.5) * inv_std.pow(3)
    ).sum(dim=0)

    # Gradient with respect to the mini-batch mean.
    dmu = (
        (dxhat * (-inv_std)).sum(dim=0)
        + dvar * (-2.0 * centered / m).sum(dim=0)
    )

    # Gradient with respect to the original input.
    dx = (
        dxhat * inv_std
        + dvar * (2.0 * centered / m)
        + dmu / m
    )

    # Gradients with respect to the learnable scale and shift.
    dgamma = (dy * xhat).sum(dim=0)
    dbeta = dy.sum(dim=0)

    return dx, dgamma, dbeta


class BatchNormFn(torch.autograd.Function):
    """
    Custom PyTorch autograd function for Batch Normalization.

    Uses the manually implemented forward and backward passes.
    """

    @staticmethod
    def forward(ctx, x, gamma, beta, eps=1e-5):
        """
        Execute the Batch Normalizing Transform and save
        intermediate values required for the backward pass.
        """
        # Perform the forward pass using the previous step's function.
        y, cache = batch_norm_forward(x, gamma, beta, eps)

        # Unpack cached intermediate values.
        xhat, mu, var = cache

        # Save tensors required for gradient computation.
        ctx.save_for_backward(x, gamma, xhat, mu, var)

        # Save epsilon for use during the backward pass.
        ctx.eps = eps

        return y

    @staticmethod
    def backward(ctx, dy):
        """
        Execute the manually implemented backward pass.

        Returns one gradient for each input to forward.
        """
        # Retrieve saved tensors.
        x, gamma, xhat, mu, var = ctx.saved_tensors

        # Compute gradients using the manual chain-rule implementation.
        dx, dgamma, dbeta = batch_norm_backward(
            dy,
            x,
            gamma,
            (xhat, mu, var),
            ctx.eps
        )

        # Return gradients corresponding to:
        # x, gamma, beta, and eps respectively.
        return dx, dgamma, dbeta, None

