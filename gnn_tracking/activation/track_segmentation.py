import torch

from torch import Tensor
from torch_geometric import EdgeIndex

class TrackSegmentation(torch.autograd.Function):

    @staticmethod
    def forward(ctx, A : Tensor):
        """
        Computes the forward pass

        Args:
            A (EdgeIndex): Weighted Sparsity Matrix for incoming edges

        Returns:
            torch.Tensor: Weighted Sparsity Matrix for incoming edges with all weights in a row not equal to the row's maximum weight zeroed out.
        """
        zero_adj = torch.zeros_like(A, requires_grad=True)   
 
        _, row_indices = torch.max(input=A, dim=-2, keepdim=True)
        # print("A shape: ", A.shape)
        # print("row indices shape: ", row_indices.shape)
        zero_adj[:, row_indices] = A[:,row_indices]
        
        _, col_indices = torch.max(input=zero_adj, dim=-1, keepdim=True)

        zero_adj[:,col_indices] = A[:,col_indices]
   
        mask = A == zero_adj
        ctx.save_for_backward(mask)        

        return zero_adj
    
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