import copy
from typing import Union


import torch
import torch.nn.functional as F

from torch import Tensor
from torch_geometric import EdgeIndex
from torch_geometric.nn.pool import EdgePooling
from torch_geometric.utils import degree

class HardEdgeRemover(torch.autograd.Function):

    @staticmethod
    def forward(ctx, A: torch.Tensor):
        """
        Sequentially remove edges:
        1. Keep only the maximum incoming edge for each node.
        2. From that result, keep only the maximum outgoing edge for each node.

        Args:
            A (Tensor): Dense weighted adjacency matrix of shape:
                        [N, N] or [B, N, N] for batched graphs.

        Returns:
            Tensor: Filtered adjacency matrix of the same shape as A.
        """

        batched = A.dim() > 2
        zero_adj = torch.zeros_like(A)

        in_dim = 0 if not batched else 1
        _, in_idx = torch.max(A, dim=in_dim, keepdim=True)

        if batched:
            batch_idx = torch.arange(A.size(0), device=A.device).view(-1, 1, 1)
            node_idx = torch.arange(A.size(1), device=A.device).view(1, -1, 1)
            zero_adj[batch_idx, in_idx, node_idx] = A[batch_idx, in_idx, node_idx]
        else:
            node_idx = torch.arange(A.size(0), device=A.device).view(-1, 1)
            zero_adj[in_idx, node_idx] = A[in_idx, node_idx]

        out_dim = 1 if not batched else 2
        _, out_idx = torch.max(zero_adj, dim=out_dim, keepdim=True)

        final_adj = torch.zeros_like(A)
        if batched:
            batch_idx = torch.arange(A.size(0), device=A.device).view(-1, 1, 1)
            node_idx = torch.arange(A.size(1), device=A.device).view(1, -1, 1)
            final_adj[batch_idx, node_idx, out_idx] = zero_adj[batch_idx, node_idx, out_idx]
        else:
            node_idx = torch.arange(A.size(0), device=A.device).view(-1, 1)
            final_adj[node_idx, out_idx] = zero_adj[node_idx, out_idx]

        mask = final_adj != 0

        ctx.save_for_backward(mask)

        return final_adj


    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Computes the backward pass

        Args:
            grad_output (torch.Tensor): Gradient of the loss with respect to the output of this activation layer

        Returns:
            torch.Tensor: Gradient of the loss with respect to the input of this activation layer
        """

        mask, = ctx.saved_tensors
        return grad_output * mask.float()
    
class SoftEdgeRemover(torch.nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self, A : Tensor, tau : Union[int, float]):
        """
        Computes the forward pass

        Args:
            A (EdgeIndex): Weighted Dense Adjacency Matrix for incoming edges

        Returns:
            torch.Tensor: Weighted Dense Adjacency Matrix that approximates
              HardEdgeRemover using a smooth softmax-based function.
        """

        if A.dim() == 2:
            A = A.unsqueeze(0)

        incoming_weights = F.softmax(A * tau, dim=1)
        A_temp = A * incoming_weights 

        outgoing_weights = F.softmax(A_temp * tau, dim=2)
        A_out = A * outgoing_weights

        return A_out
    
class GumbelEdgeRemover(torch.nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self, A, tau = 1, hard : bool = False, as_probs : bool = True, reverse_direction : bool = False):

        if A.dim() == 2:
            A = A.unsqueeze(0)

        if reverse_direction:

            outgoing_mask = F.gumbel_softmax(A, tau=tau, hard=hard, dim=2)
            A_temp = A * outgoing_mask

            incoming_mask = F.gumbel_softmax(A_temp, tau=tau, hard=hard, dim=1)
            mask = incoming_mask

        else:
            
            incoming_mask = F.gumbel_softmax(A, tau=tau, hard=hard, dim=1)
            A_temp = A * incoming_mask

            outgoing_mask = F.gumbel_softmax(A_temp, tau=tau, hard=hard, dim=2)
            mask = outgoing_mask

        if as_probs:
            A_out = mask
        else:
            A_out = A * mask

        return A_out
    
 
class TrackSegmentation(torch.nn.Module):

    def __init__(self):

        super().__init__()

        self.soft_remover = SoftEdgeRemover()

    def forward(self, A : Tensor, temperature : Union[float, int] = 1, training : bool = False):
        """
        Computes the forward pass

        Args:
            A (EdgeIndex): Weighted Sparsity Matrix for incoming edges

        Returns:
            torch.Tensor: Weighted Sparsity Matrix for incoming edges with all weights in a row not equal to the row's maximum weight zeroed out.
        """
        assert temperature > 0
        if not training:
            return HardEdgeRemover.apply(A)
        else:
            return self.soft_remover(A, temperature)
        


        