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

# Step 4 - BatchNorm
import torch.nn as nn


class BatchNorm(nn.Module):
    """
    Batch Normalization layer supporting fully connected and
    convolutional inputs.

    During training, the layer normalizes inputs using mini-batch
    statistics and updates running population statistics.

    During evaluation, it uses the accumulated running statistics.
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        """
        Initialize learnable parameters and running statistics.

        Args:
            num_features (int): Number of features or channels.
            eps (float): Small constant for numerical stability.
            momentum (float): Momentum used to update running statistics.
        """
        super().__init__()

        self.eps = eps
        self.momentum = momentum

        # Learnable scale and shift parameters.
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

        # Running population statistics used during evaluation.
        self.register_buffer(
            "running_mean",
            torch.zeros(num_features)
        )
        self.register_buffer(
            "running_var",
            torch.ones(num_features)
        )

        # Store the most recently observed mini-batch statistics.
        self.batch_mean = None
        self.batch_var = None
        self.batch_size = 0

    def forward(self, x):
        """
        Apply Batch Normalization to a 2-D or 4-D input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (m, d) or
                (m, C, H, W).

        Returns:
            torch.Tensor: Batch-normalized output with the same
                shape as the input.
        """
        # Identify whether the input is convolutional.
        is_conv = x.dim() == 4

        if is_conv:
            # Move channels to the last dimension and flatten
            # spatial positions into additional observations.
            batch_size, channels, height, width = x.shape

            flat = (
                x.permute(0, 2, 3, 1)
                 .reshape(-1, channels)
            )

        elif x.dim() == 2:
            # Fully connected input is already in (m, d) format.
            flat = x

        else:
            raise ValueError(
                "BatchNorm expects a 2-D or 4-D input tensor."
            )

        # Number of observations used to compute each feature's
        # mini-batch statistics.
        n = flat.shape[0]

        if self.training:
            # Apply the custom Batch Normalization autograd function.
            y = BatchNormFn.apply(
                flat,
                self.gamma,
                self.beta,
                self.eps
            )

            # Calculate and update running statistics without
            # tracking these operations in the computational graph.
            with torch.no_grad():

                # Mini-batch mean for each feature.
                batch_mean = flat.mean(dim=0)

                # Mini-batch variance, calculated using division by n.
                batch_var = (
                    (flat - batch_mean) ** 2
                ).mean(dim=0)

                # Save the current mini-batch statistics.
                self.batch_mean = batch_mean
                self.batch_var = batch_var
                self.batch_size = n

                # Convert the biased mini-batch variance into
                # an unbiased estimate for the running variance.
                if n > 1:
                    unbiased_var = batch_var * n / (n - 1)
                else:
                    raise ValueError(
                        "Training BatchNorm requires at least "
                        "two observations per feature."
                    )

                # Update the running population mean.
                self.running_mean.mul_(
                    1.0 - self.momentum
                ).add_(
                    self.momentum * batch_mean
                )

                # Update the running population variance.
                self.running_var.mul_(
                    1.0 - self.momentum
                ).add_(
                    self.momentum * unbiased_var
                )

        else:
            # Evaluation mode: use stored running statistics.
            # No mini-batch statistics or running averages are updated.
            y = (
                self.gamma
                * (flat - self.running_mean)
                / torch.sqrt(self.running_var + self.eps)
                + self.beta
            )

        # Restore the original convolutional tensor layout.
        if is_conv:
            y = (
                y.reshape(batch_size, height, width, channels)
                 .permute(0, 3, 1, 2)
            )

        return y

# Step 5 - population_statistics
def population_statistics(model, batches):
    """
    Estimate population statistics for every BatchNorm layer
    by evaluating the model over multiple training batches.

    The running mean is calculated as the average of the
    mini-batch means.

    The running variance is calculated as the average of the
    unbiased mini-batch variances.

    Args:
        model (nn.Module): Model containing BatchNorm layers.
        batches (list): List of input tensors with the same
            number of rows.

    Returns:
        nn.Module: The model with updated population statistics
            in evaluation mode.
    """
    if not batches:
        raise ValueError("batches must contain at least one batch.")

    # Find all BatchNorm layers in the model.
    bn_layers = [
        module
        for module in model.modules()
        if isinstance(module, BatchNorm)
    ]

    # Store the batch statistics collected for each BatchNorm layer.
    statistics = {
        layer: {
            "means": [],
            "unbiased_vars": []
        }
        for layer in bn_layers
    }

    # Put the model into training mode.
    model.train()

    # Run the model over all batches without computing gradients.
    with torch.no_grad():
        for batch in batches:

            # Reset cached statistics to ensure each layer
            # provides fresh values for the current batch.
            for layer in bn_layers:
                layer.batch_mean = None
                layer.batch_var = None
                layer.batch_size = 0

            # Forward pass through the model.
            model(batch)

            # Collect statistics from every BatchNorm layer.
            for layer in bn_layers:

                batch_mean = layer.batch_mean
                batch_var = layer.batch_var
                n = layer.batch_size

                if batch_mean is None or batch_var is None:
                    raise RuntimeError(
                        "A BatchNorm layer did not produce "
                        "batch statistics during the forward pass."
                    )

                if n <= 1:
                    raise ValueError(
                        "Each BatchNorm layer must observe "
                        "at least two samples per batch."
                    )

                # Store the mini-batch mean.
                statistics[layer]["means"].append(
                    batch_mean.detach().clone()
                )

                # Convert the biased mini-batch variance into
                # an unbiased variance estimate.
                unbiased_var = batch_var * n / (n - 1)

                statistics[layer]["unbiased_vars"].append(
                    unbiased_var.detach().clone()
                )

    # Replace the running statistics with population estimates.
    with torch.no_grad():
        for layer in bn_layers:

            # Average the mini-batch means.
            population_mean = torch.stack(
                statistics[layer]["means"],
                dim=0
            ).mean(dim=0)

            # Average the unbiased mini-batch variances.
            population_var = torch.stack(
                statistics[layer]["unbiased_vars"],
                dim=0
            ).mean(dim=0)

            # Update the registered buffers in place.
            layer.running_mean.copy_(population_mean)
            layer.running_var.copy_(population_var)

    # Switch the entire model to evaluation mode.
    model.eval()

    return model

# Step 6 - inference_transform
def inference_transform(bn):
    """
    Convert a frozen BatchNorm layer into an equivalent linear
    transformation using its population statistics.

    Args:
        bn (BatchNorm): BatchNorm layer with estimated running
            mean and variance.

    Returns:
        tuple:
            scale (torch.Tensor): Effective scale per activation.
            shift (torch.Tensor): Effective shift per activation.
    """
    # Perform the transformation without tracking gradients.
    with torch.no_grad():

        # Compute the effective scale for each activation.
        scale = bn.gamma / torch.sqrt(bn.running_var + bn.eps)

        # Compute the effective shift for each activation.
        shift = bn.beta - scale * bn.running_mean

    return scale, shift


def apply_inference(x, scale, shift):
    """
    Apply the folded BatchNorm inference transformation.

    Supports fully connected inputs of shape (m, d) and
    convolutional inputs of shape (m, C, H, W).

    Args:
        x (torch.Tensor): Input tensor.
        scale (torch.Tensor): Effective scale per activation.
        shift (torch.Tensor): Effective shift per activation.

    Returns:
        torch.Tensor: Transformed output with the same shape as x.
    """
    if x.dim() == 2:
        # Fully connected input: broadcast across the batch dimension.
        return scale * x + shift

    elif x.dim() == 4:
        # Convolutional input: reshape parameters to broadcast
        # independently across batch and spatial dimensions.
        scale = scale.view(1, -1, 1, 1)
        shift = shift.view(1, -1, 1, 1)

        return scale * x + shift

    else:
        raise ValueError(
            "Expected a 2-D or 4-D input tensor, "
            f"but received a {x.dim()}-D tensor."
        )

# Step 7 - scale_invariance
def scale_invariance(u, W, a, r):
    """
    Measure the scale invariance of a batch-normalized layer.

    Compares the forward outputs, input gradients, and weight
    gradients when the weight matrix is multiplied by a positive
    scalar.

    Args:
        u (torch.Tensor): Input mini-batch of shape (m, n_in).
        W (torch.Tensor): Weight matrix of shape (d, n_in).
        a (float): Positive scaling factor.
        r (torch.Tensor): Fixed tensor of shape (m, d) used
            to define the scalar loss.

    Returns:
        tuple:
            max_diff (float): Largest absolute difference between
                the two forward outputs.
            input_ratio (float): Ratio of input-gradient norms
                for the scaled and original weight matrices.
            weight_ratio (float): Ratio of weight-gradient norms
                for the scaled and original weight matrices.
    """
    if a <= 0:
        raise ValueError("The scaling factor a must be positive.")

    # Run one experiment using a fresh input and weight matrix.
    def run_experiment(matrix):
        # Create fresh leaf tensors that require gradients.
        u_leaf = u.detach().clone().requires_grad_(True)
        M_leaf = matrix.detach().clone().requires_grad_(True)

        # Compute the linear transformation.
        z = u_leaf @ M_leaf.T

        # Initialize gamma and beta as required.
        d = M_leaf.shape[0]

        gamma = torch.ones(
            d,
            dtype=u.dtype,
            device=u.device
        )

        beta = torch.zeros(
            d,
            dtype=u.dtype,
            device=u.device
        )

        # Apply Batch Normalization with eps=0.0.
        y, _ = batch_norm_forward(
            z,
            gamma,
            beta,
            eps=0.0
        )

        # Compute the scalar loss.
        loss = (y * r).sum()

        # Calculate gradients with respect to input and weights.
        loss.backward()

        # Return outputs and gradients.
        return (
            y.detach(),
            u_leaf.grad.detach(),
            M_leaf.grad.detach()
        )

    # Experiment 1: Original weight matrix W.
    y_original, du_original, dW_original = run_experiment(W)

    # Experiment 2: Scaled weight matrix a * W.
    y_scaled, du_scaled, dW_scaled = run_experiment(a * W)

    # Measure the maximum absolute difference between outputs.
    max_diff = (y_original - y_scaled).abs().max().item()

    # Compare the norms of the input gradients.
    input_ratio = (
        torch.linalg.vector_norm(du_scaled)
        / torch.linalg.vector_norm(du_original)
    ).item()

    # Compare the norms of the weight gradients.
    weight_ratio = (
        torch.linalg.vector_norm(dW_scaled)
        / torch.linalg.vector_norm(dW_original)
    ).item()

    return max_diff, input_ratio, weight_ratio

# Step 8 - load_mnist
import os
import tempfile
import urllib.request
import numpy as np


def load_mnist(n_train=60000, n_test=10000):
    """
    Load MNIST as binary images for classification.

    Downloads the MNIST dataset if it is not already available
    in the system's temporary directory.

    Each image is converted into a binary vector of 784 values:
    pixels greater than 127 become 1.0, and all others become 0.0.

    Args:
        n_train (int): Number of training images to load.
        n_test (int): Number of test images to load.

    Returns:
        dict: A dictionary containing:
            x_train: Training images of shape (n_train, 784),
                     dtype torch.float32.
            y_train: Training labels, dtype torch.long.
            x_test: Test images of shape (n_test, 784),
                    dtype torch.float32.
            y_test: Test labels, dtype torch.long.
    """
    # URL of the MNIST dataset.
    url = (
        "https://storage.googleapis.com/"
        "tensorflow/tf-keras-datasets/mnist.npz"
    )

    # Store the dataset in the system's temporary directory.
    data_path = os.path.join(
        tempfile.gettempdir(),
        "mnist.npz"
    )

    # Download the dataset only if it does not already exist.
    if not os.path.exists(data_path):
        urllib.request.urlretrieve(url, data_path)

    # Load the dataset using NumPy.
    with np.load(data_path) as data:

        # Select the first n_train training images and labels.
        x_train = data["x_train"][:n_train]
        y_train = data["y_train"][:n_train]

        # Select the first n_test test images and labels.
        x_test = data["x_test"][:n_test]
        y_test = data["y_test"][:n_test]

    # Convert grayscale training images into binary images.
    # Pixels above 127 become 1.0; all others become 0.0.
    x_train = (x_train > 127).astype(np.float32)

    # Flatten each training image from (28, 28) into (784,).
    x_train = x_train.reshape(-1, 784)

    # Convert grayscale test images into binary images.
    x_test = (x_test > 127).astype(np.float32)

    # Flatten each test image into 784 features.
    x_test = x_test.reshape(-1, 784)

    # Convert images into PyTorch float32 tensors.
    x_train = torch.from_numpy(x_train)
    x_test = torch.from_numpy(x_test)

    # Convert labels into PyTorch long tensors.
    y_train = torch.from_numpy(
        y_train.astype(np.int64)
    )
    y_test = torch.from_numpy(
        y_test.astype(np.int64)
    )

    # Return the dataset in the required dictionary format.
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test
    }

# Step 9 - MLP
class MLP(nn.Module):
    """
    Multilayer Perceptron for the MNIST classification experiment.

    Supports optional Batch Normalization before each hidden-layer
    activation and provides sigmoid or ReLU activation functions.
    """

    def __init__(
        self,
        bn=False,
        activation="sigmoid",
        depth=3,
        width=100,
        init_std=0.1
    ):
        """
        Initialize the MLP architecture and its parameters.

        Args:
            bn (bool): Whether to apply Batch Normalization
                before each hidden-layer activation.
            activation (str): Hidden-layer activation function,
                either "sigmoid" or "relu".
            depth (int): Number of hidden layers.
            width (int): Number of neurons in each hidden layer.
            init_std (float): Standard deviation for Gaussian
                weight initialization.
        """
        super().__init__()

        # Validate the activation function.
        if activation not in ("sigmoid", "relu"):
            raise ValueError(
                "activation must be either 'sigmoid' or 'relu'."
            )

        if depth < 1:
            raise ValueError("depth must be at least 1.")

        if width < 1:
            raise ValueError("width must be at least 1.")

        # Store the network configuration.
        self.bn = bn
        self.activation = activation
        self.depth = depth
        self.width = width

        # Create the hidden linear layers.
        # The first layer accepts 784 input features.
        # Subsequent layers accept width input features.
        # When Batch Normalization is enabled, hidden layers
        # do not use biases.
        self.linears = nn.ModuleList()

        for i in range(depth):
            in_features = 784 if i == 0 else width

            self.linears.append(
                nn.Linear(
                    in_features,
                    width,
                    bias=not bn
                )
            )

        # Create one BatchNorm layer for each hidden layer
        # when Batch Normalization is enabled.
        self.norms = nn.ModuleList()

        if bn:
            self.norms = nn.ModuleList(
                [BatchNorm(width) for _ in range(depth)]
            )

        # Output layer: 10 classes corresponding to MNIST digits.
        self.out = nn.Linear(width, 10)

        # Initialize all hidden-layer and output-layer weights
        # from a Gaussian distribution N(0, init_std^2).
        # Initialize all available biases to zero.
        for layer in list(self.linears) + [self.out]:

            nn.init.normal_(
                layer.weight,
                mean=0.0,
                std=init_std
            )

            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

        # Store the inputs to each hidden-layer nonlinearity.
        self.nonlin_inputs = []

    def forward(self, x):
        """
        Perform the forward pass through the MLP.

        Args:
            x (torch.Tensor): Input images of shape (m, 784).

        Returns:
            torch.Tensor: Classification logits of shape (m, 10).
        """
        # Create a fresh list to record the input of every
        # hidden-layer nonlinearity during this forward pass.
        self.nonlin_inputs = []

        # Process each hidden layer.
        for i, linear in enumerate(self.linears):

            # Apply the linear transformation.
            x = linear(x)

            # Apply Batch Normalization when enabled.
            if self.bn:
                x = self.norms[i](x)

            # Record the input before applying the activation.
            self.nonlin_inputs.append(x)

            # Apply the selected activation function.
            if self.activation == "sigmoid":
                x = torch.sigmoid(x)
            else:
                x = torch.relu(x)

        # Produce the final classification logits.
        return self.out(x)

# Step 10 - train
import copy
import torch.nn.functional as F


def accuracy(model, x, y):
    """
    Calculate classification accuracy on a dataset.

    The model is temporarily switched to evaluation mode.
    After evaluation, it is returned to training mode.

    Args:
        model (nn.Module): Neural network to evaluate.
        x (torch.Tensor): Input features.
        y (torch.Tensor): Ground-truth labels.

    Returns:
        float: Fraction of correctly classified examples.
    """
    # Switch to evaluation mode.
    model.eval()

    # Evaluate without computing gradients.
    with torch.no_grad():
        logits = model(x)

        # Get the predicted class for each example.
        predictions = logits.argmax(dim=1)

        # Calculate the fraction of correct predictions.
        acc = (predictions == y).float().mean().item()

    # Restore training mode.
    model.train()

    return float(acc)


def train(
    model,
    data,
    steps,
    lr,
    batch_size=60,
    seed=0,
    eval_every=500,
    probe_size=500
):
    """
    Train a neural network using mini-batch stochastic gradient
    descent and track accuracy, activation percentiles, and loss.

    At each evaluation checkpoint, metrics are recorded before
    performing the corresponding optimization update.

    Args:
        model (nn.Module): Neural network to train.
        data (dict): Dataset containing x_train, y_train,
            x_test, and y_test.
        steps (int): Number of SGD optimization steps.
        lr (float): Learning rate.
        batch_size (int): Number of examples per mini-batch.
        seed (int): Random seed for mini-batch sampling.
        eval_every (int): Interval between evaluation checkpoints.
        probe_size (int): Number of test examples used to measure
            activation percentiles.

    Returns:
        dict: Training history containing:
            step: Evaluation checkpoint steps.
            acc: Test accuracy at each checkpoint.
            pct: Activation percentiles (15th, 50th, 85th)
                at each checkpoint.
            loss: Training loss after every SGD update.
    """
    # Validate training configuration.
    if steps < 0:
        raise ValueError("steps must be non-negative.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if eval_every <= 0:
        raise ValueError("eval_every must be positive.")

    if probe_size <= 0:
        raise ValueError("probe_size must be positive.")

    # Retrieve the training data.
    x_train = data["x_train"]
    y_train = data["y_train"]

    # Retrieve the test data.
    x_test = data["x_test"]
    y_test = data["y_test"]

    # Number of training examples.
    n_train = x_train.shape[0]

    if n_train == 0:
        raise ValueError("The training dataset cannot be empty.")

    # Create a seeded generator for reproducible mini-batch sampling.
    g = torch.Generator().manual_seed(seed)

    # Initialize the optimizer using plain SGD.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr
    )

    # Store the training and evaluation history.
    history = {
        "step": [],
        "acc": [],
        "pct": [],
        "loss": []
    }

    # Ensure the model starts in training mode.
    model.train()

    # Iterate from step 0 through the final step.
    # Evaluation checkpoints are recorded before updates.
    for t in range(steps + 1):

        # Evaluate at regular intervals and at the final step.
        if t % eval_every == 0 or t == steps:

            # Record the current optimization step.
            history["step"].append(t)

            # Evaluate test accuracy.
            test_acc = accuracy(
                model,
                x_test,
                y_test
            )

            history["acc"].append(test_acc)

            # Create an independent copy of the model for probing.
            # This prevents probe forward passes from changing
            # the original model's running BatchNorm statistics.
            probe_model = copy.deepcopy(model)
            probe_model.train()

            # Use the first probe_size test images.
            probe_x = x_test[:probe_size]

            # Collect activation inputs without computing gradients.
            with torch.no_grad():

                # Forward pass through the copied model.
                probe_model(probe_x)

                # Extract the input to the first neuron of the
                # last hidden layer's nonlinearity.
                probe_values = (
                    probe_model.nonlin_inputs[-1][:, 0]
                )

                # Calculate the 15th, 50th, and 85th percentiles.
                percentiles = torch.quantile(
                    probe_values,
                    torch.tensor(
                        [0.15, 0.50, 0.85],
                        dtype=probe_values.dtype,
                        device=probe_values.device
                    )
                )

            # Store the percentiles as three Python floats.
            history["pct"].append(
                percentiles.cpu().tolist()
            )

        # Do not perform an additional update after the final
        # evaluation checkpoint.
        if t == steps:
            break

        # Draw a mini-batch of randomly selected training indices.
        indices = torch.randint(
            0,
            n_train,
            (batch_size,),
            generator=g
        )

        # Retrieve the corresponding mini-batch.
        x_batch = x_train[indices]
        y_batch = y_train[indices]

        # Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # Forward pass to obtain classification logits.
        logits = model(x_batch)

        # Calculate cross-entropy classification loss.
        loss = F.cross_entropy(
            logits,
            y_batch
        )

        # Backpropagate the loss.
        loss.backward()

        # Update model parameters using SGD.
        optimizer.step()

        # Record the loss after this optimization step.
        history["loss"].append(loss.item())

    return history

# Step 11 - compare_bn
def steps_to_reach(history, target):
    """
    Find the first checkpoint at which test accuracy reaches
    or exceeds the specified target.

    Args:
        history (dict): Training history containing 'step' and 'acc'.
        target (float): Target test accuracy.

    Returns:
        int or None: First checkpoint step reaching the target,
            or None if the target is never reached.
    """
    # Check accuracy at each recorded checkpoint.
    for step, acc in zip(history["step"], history["acc"]):

        # Return the first step satisfying the target.
        if acc >= target:
            return step

    # Return None if the target was never reached.
    return None


def distribution_shift(history):
    """
    Measure the average absolute change in the tracked activation
    percentiles between consecutive evaluation checkpoints.

    Args:
        history (dict): Training history containing 'pct',
            where each checkpoint has three activation percentiles.

    Returns:
        float: Mean absolute change across all consecutive
            checkpoints and all three percentiles.
            Returns 0.0 when fewer than two checkpoints exist.
    """
    # Convert the recorded percentile values into a tensor.
    pct = torch.tensor(history["pct"], dtype=torch.float64)

    # There is no distribution shift with fewer than two
    # recorded checkpoints.
    if pct.shape[0] < 2:
        return 0.0

    # Calculate absolute changes between consecutive checkpoints.
    changes = torch.abs(pct[1:] - pct[:-1])

    # Return the mean absolute change as a Python float.
    return changes.mean().item()


def compare_bn(
    data,
    steps=3000,
    lr=0.1,
    seed=0,
    eval_every=250,
    target=0.8
):
    """
    Compare an MLP without Batch Normalization against an MLP
    with Batch Normalization on the MNIST dataset.

    Both networks use the same random seed and mini-batch sampling
    sequence for a fair experimental comparison.

    Args:
        data (dict): MNIST dataset containing training and test data.
        steps (int): Number of SGD optimization steps.
        lr (float): Learning rate.
        seed (int): Random seed for reproducibility.
        eval_every (int): Evaluation interval.
        target (float): Target test accuracy.

    Returns:
        dict: Results for the baseline and BatchNorm networks.
            Each result contains:
                history: Complete training history.
                final_acc: Final recorded test accuracy.
                steps_to_target: First checkpoint reaching target.
                shift: Mean activation distribution shift.
    """

    # ---------------------------------------------------------
    # 1. Train the baseline network without Batch Normalization.
    # ---------------------------------------------------------

    # Set the random seed before initializing the network.
    torch.manual_seed(seed)

    baseline_model = MLP(bn=False)

    # Train using the specified seed and evaluation interval.
    baseline_history = train(
        baseline_model,
        data,
        steps=steps,
        lr=lr,
        seed=seed,
        eval_every=eval_every
    )

    # Summarize the baseline network's results.
    baseline_result = {
        "history": baseline_history,
        "final_acc": baseline_history["acc"][-1],
        "steps_to_target": steps_to_reach(
            baseline_history,
            target
        ),
        "shift": distribution_shift(baseline_history)
    }

    # ---------------------------------------------------------
    # 2. Train the network with Batch Normalization.
    # ---------------------------------------------------------

    # Reset the seed so both networks use reproducible
    # initialization and the same training mini-batches.
    torch.manual_seed(seed)

    bn_model = MLP(bn=True)

    # Train the BatchNorm network using identical settings.
    bn_history = train(
        bn_model,
        data,
        steps=steps,
        lr=lr,
        seed=seed,
        eval_every=eval_every
    )

    # Summarize the BatchNorm network's results.
    bn_result = {
        "history": bn_history,
        "final_acc": bn_history["acc"][-1],
        "steps_to_target": steps_to_reach(
            bn_history,
            target
        ),
        "shift": distribution_shift(bn_history)
    }

    # Return both experimental results.
    return {
        "baseline": baseline_result,
        "bn": bn_result
    }

# Step 12 - learning_rate_study
import math


def learning_rate_study(
    data,
    base_lr=0.1,
    factors=(1, 5, 30),
    steps=1000,
    seed=0
):
    """
    Compare learning-rate sensitivity of MLP networks with
    and without Batch Normalization.

    Each network is trained using ReLU activation at different
    multiples of the base learning rate.

    Args:
        data (dict): MNIST dataset containing training and test data.
        base_lr (float): Base learning rate.
        factors (tuple): Multipliers applied to the base learning rate.
        steps (int): Number of SGD optimization steps per experiment.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Results organized by network type and learning-rate
            multiplier.

            Structure:
            {
                "baseline": {
                    factor: {
                        "acc": float,
                        "diverged": bool
                    }
                },
                "bn": {
                    factor: {
                        "acc": float,
                        "diverged": bool
                    }
                }
            }
    """
    # Store the experimental results.
    results = {
        "baseline": {},
        "bn": {}
    }

    # Compare networks without and with Batch Normalization.
    configurations = (
        ("baseline", False),
        ("bn", True)
    )

    for name, use_bn in configurations:

        # Run an independent experiment for each learning-rate factor.
        for f in factors:

            # Reset the random seed before model initialization.
            torch.manual_seed(seed)

            # Build the three-hidden-layer ReLU network.
            model = MLP(
                bn=use_bn,
                activation="relu"
            )

            # Calculate the effective learning rate.
            lr = base_lr * f

            # Train the model and record its training history.
            history = train(
                model,
                data,
                steps=steps,
                lr=lr,
                seed=seed,
                eval_every=steps
            )

            # Retrieve the final training loss.
            final_loss = history["loss"][-1]

            # Determine whether the training diverged.
            diverged = not math.isfinite(final_loss)

            # Record final test accuracy and divergence status.
            results[name][f] = {
                "acc": history["acc"][-1],
                "diverged": diverged
            }

    return results

