import torch
import torch.nn as nn

import torch.nn.functional as Func
import math
from typing import Tuple, List
from jaxtyping import Float as F

# ! TODO:
# ! Use single Einsum for batch matrix multiplication and hadamard product.


class ActLayer(nn.Module):
    """
    Implementation of single layer of ActNet model.
    This layer implements the forward pass: S(Lambda . Phi(x)) where:
    - Phi(x) = beta * B(x) is the inner function expansion matrix
    - B(x) is the basis expansion matrix
    - Lambda is the trainable coefficient matrix
    - S is the row sum operation
    - . is the Hadamard product
    ActLayer_{Lambda, beta}(x) = S(Lambda . beta * B(x))

    Args:
        input_dim (int): Input dimension d
        output_dim (int): Output dimension m
        num_basis (int): Number of basis functions N (typically 4)
        bias (bool): Whether to include additive bias
        freeze_basis (bool): Whether to freeze the basis functions
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_basis: int = 4,
        bias: bool = True,
        freeze_basis: bool = True,
    ):
        super(ActLayer, self).__init__()
        self.input_dim = input_dim  # d
        self.output_dim = output_dim  # m
        self.num_basis = num_basis  # N
        self.freeze_basis = freeze_basis

        # Trainable parameters
        # beta of size (output_dim, num_basis)
        self.beta = nn.Parameter(torch.empty(output_dim, num_basis))
        # Lambda of size (output_dim, input_dim)
        self.Lambda = nn.Parameter(torch.empty(output_dim, input_dim))
        # Optional bias term of size (output_dim)
        self.bias = nn.Parameter(torch.zeros(output_dim)) if bias else None

        if self.freeze_basis:
            # Fixed parameters for basis functions (not trainable). Buffer to GPU.
            # Frequencies omega_i samples from N(0,1) for each basis function
            self.register_buffer(
                "frequencies", torch.randn(num_basis).unsqueeze(0).unsqueeze(-1)
            )  # (1, num_basis, 1)
            # Phases p_i initialized to 0 for each basis function
            self.register_buffer(
                "phases", torch.zeros(num_basis).unsqueeze(0).unsqueeze(-1)
            )  # (1, num_basis, 1)

        else:
            self.frequencies = nn.Parameter(
                torch.randn(num_basis).unsqueeze(0).unsqueeze(-1)
            )  # (1, num_basis, 1)
            self.phases = nn.Parameter(
                torch.zeros(num_basis).unsqueeze(0).unsqueeze(-1)
            )  # (1, num_basis, 1)

        # Initialize parameters
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """
        Initialize trainable parameters.
        beta ~ Uniform/Gaussian with std = 1/sqrt(N)
        Lambda ~ Uniform/Gaussian with std = 1/sqrt(d)
        """
        # Initialize beta with std = 1/sqrt(N)
        bound_beta = math.sqrt(3.0 / self.num_basis)
        nn.init.uniform_(self.beta, -bound_beta, bound_beta)

        # Initialize Lambda with std = 1/sqrt(d)
        bound_lambda = math.sqrt(3.0 / self.input_dim)
        nn.init.uniform_(self.Lambda, -bound_lambda, bound_lambda)

    def _compute_mean_std(
        self,
        freq: F[torch.Tensor, "1 num_basis 1"],
        phase: F[torch.Tensor, "1 num_basis 1"],
    ) -> Tuple[F[torch.Tensor, "1 num_basis 1"], F[torch.Tensor, "1 num_basis 1"]]:
        """
        Compute mean and std of basis functions
        mu(omega_i, p_i) = e^{-omega^2/2} sin(p_i)
        sigma(omege_i, p_i) = √{1/2 - 1/2 e^{-2*omega^2} cos(2p_i) - mu²}

        Args:
            freq: Frequencies tensor of shape (1, num_basis, 1)
            phase: Phases tensor of shape (1, num_basis, 1)

        Returns:
            Tuple of (mean, std) tensors both shape (1, num_basis, 1)
        """
        mean = torch.exp(-freq.pow(2) / 2) * torch.sin(phase)  # (1, num_basis, 1)
        var = (
            0.5 - 0.5 * torch.exp(-2 * freq.pow(2)) * torch.cos(2 * phase) - mean.pow(2)
        )
        std = torch.sqrt(var)  # (1, num_basis, 1)
        return mean, std

    def _compute_basis_matrix(
        self, x: F[torch.Tensor, "batch_size input_dim"]
    ) -> F[torch.Tensor, "batch_size num_basis input_dim"]:
        """
        Compute basis expansion matrix B(x) where B(x)_{ij} = b_i(x_j).

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            B(x): Basis matrix of shape (batch_size, num_basis, input_dim)
        """
        mean_of_basis, std_of_basis = self._compute_mean_std(
            self.frequencies, self.phases
        )  # (1, num_basis, 1)

        # Reshape x for broadcasting
        x_expanded = x.unsqueeze(1)  # (batch_size, 1, input_dim)

        basis_values = torch.sin(
            self.frequencies * x_expanded + self.phases
        )  # (batch_size, num_basis, input_dim)

        basis_matrix = (basis_values - mean_of_basis) / (
            std_of_basis + 1e-8
        )  # (batch_size, num_basis, input_dim)

        return basis_matrix

    def forward(
        self, x: F[torch.Tensor, "batch_size input_dim"]
    ) -> F[torch.Tensor, "batch_size output_dim"]:
        """
        ActLayer_{Lambda, beta}(x) = S(Lambda . beta * B(x))

        Steps:
        1. Compute basis expansion matrix B(x) of shape (batch, num_basis, input_dim)
        2. Compute inner function matrix Phi(x) = beta * B(x): of shape (batch, output_dim, input_dim)
        3. Apply Hadamard product with Lambda: Lambda . Phi(x): of shape (batch, output_dim, input_dim)
        4. Sum along last dimension: S(Lambda . Phi(x)) of shape (batch, output_dim)

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        batch_size = x.shape[0]

        basis_matrix = self._compute_basis_matrix(
            x
        )  # (batch_size, num_basis, input_dim)

        phi_matrix = torch.einsum(
            "mN,bNd->bmd", self.beta, basis_matrix
        )  # Multiply beta and basis matrix per each batch in basis matrix.
        # Note we could just directly multiply them since pytorch will handle broadcasting.

        hadamard_product = (
            self.Lambda.unsqueeze(0) * phi_matrix
        )  # (batch_size, output_dim, input_dim)

        output = torch.sum(hadamard_product, dim=-1)  # (batch_size, output_dim)

        if self.bias is not None:
            output = output + self.bias

        return output


class ActNet(nn.Module):
    """
    Implementation of the ActNet model consisting of an input linear projection,
    multiple ActLayers, and an output linear projection.

    Args:
        input_dim (int): Input feature dimension
        output_dim (int): Output dimension
        embedding_dim (int): Embedding dimension d used for ActLayers
        hidden_dims (List[int]): List of hidden dimension m used for ActLayers
        op_order: order of operations contained in each intermediate block. This
            should be a string containing only 'A' (ActLayer), 'S' (Skip
            connection) or 'L' (LayerNorm) characters. (default: 'A')
        num_basis (int): Number of basis functions N per ActLayer (typically 4)
        omega_0 (float): Frequency scaling parameter
        bias (bool): Whether to include bias in ActLayers
        train_omega_0 (bool): Whether to train the omega_0 parameter
        freeze_basis (bool): Whether to freeze the basis functions
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        embedding_dim: int,
        hidden_dims: List[int],
        op_order: str = "A",
        num_basis: int = 4,
        omega_0: float = 30.0,
        bias: bool = True,
        train_omega_0: bool = False,
        freeze_basis: bool = True,
    ):
        super(ActNet, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.embedding_dim = embedding_dim
        self.hidden_dims = hidden_dims
        self.num_basis = num_basis
        self.train_omega_0 = train_omega_0
        self.freeze_basis = freeze_basis
        self.op_order = op_order
        if self.train_omega_0:
            self.omega_0 = nn.Parameter(torch.tensor(omega_0))
        else:
            self.omega_0 = nn.Parameter(torch.tensor(omega_0))

        # Input linear projection layer
        self.input_projection = nn.Linear(input_dim, embedding_dim)

        # Create ActLayers
        self.act_layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            if i == 0:
                input_dim = embedding_dim
            else:
                input_dim = hidden_dims[i - 1]
            act_layer = ActLayer(
                input_dim=input_dim,
                output_dim=hidden_dims[i],
                num_basis=num_basis,
                bias=bias,
                freeze_basis=freeze_basis,
            )
            self.act_layers.append(act_layer)

        # Output linear projection layer
        self.output_projection = nn.Linear(hidden_dims[-1], output_dim)

        # Residual projections
        self.residual_projections = nn.ModuleList()
        for i in range(len(hidden_dims)):
            if i == 0:
                input_dim_layer = embedding_dim
            else:
                input_dim_layer = hidden_dims[i - 1]

            if input_dim_layer != hidden_dims[i] and "S" in op_order:
                self.residual_projections.append(
                    nn.Linear(input_dim_layer, hidden_dims[i])
                )
            else:
                self.residual_projections.append(None)

    def forward(
        self, x: F[torch.Tensor, "batch_size input_dim"]
    ) -> F[torch.Tensor, "batch_size output_dim"]:
        """
        Forward pass through the ActNet model.

        Steps:
        1. Scale input by omega_0
        2. Input projection
        3. Pass through each ActLayer
        4. Output projection

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        # Scale input by omega_0
        x = self.omega_0 * x

        # Input projection
        x = self.input_projection(x)

        # Pass through each ActLayer
        for i, act_layer in enumerate(self.act_layers):
            y = x
            for op in self.op_order:
                if op == "A":
                    x = act_layer(x)
                elif op == "S":
                    if self.residual_projections[i] is not None:
                        y = self.residual_projections[i](y)
                    x = x + y
                elif op == "L":
                    x = Func.layer_norm(x, x.shape[1:])

        # Output projection
        x = self.output_projection(x)

        return x


if __name__ == "__main__":
    # Example usage
    input_dim = 2
    output_dim = 1
    num_basis = 4
    omega_0 = 1.0

    layer = ActLayer(input_dim, output_dim, num_basis)

    # Create a random input tensor of shape (batch_size, input_dim)
    batch_size = 65536
    x = torch.randn(batch_size, input_dim)

    # Forward pass
    output = layer(x)
    print("Output shape:", output.shape)  # Should be (batch_size, output_dim)

    # Example ActNet usage
    embedding_dim = 64
    hidden_dims = [64, 128, 64]  # Example hidden dimensions
    op_order = "A, S, L"
    model = ActNet(
        input_dim=input_dim,
        output_dim=output_dim,
        embedding_dim=embedding_dim,
        hidden_dims=hidden_dims,
        op_order=op_order,
        num_basis=num_basis,
        omega_0=omega_0,
    )

    output = model(x)
    print("ActNet output shape:", output.shape)  # Should be (batch_size, output_dim)
