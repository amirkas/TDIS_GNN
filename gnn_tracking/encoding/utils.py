
import torch
import torch.nn.functional as F

class SinkhornKnopp(torch.nn.Module):
    """
    Normalize an NxN matrix such that it is doubly stochastic in a differentiable manner (all rows and columns sum to 1).
    """
    def __init__(self):

        super().__init__()

    def forward(self, adj, num_iters : int = 10, eps=1e-8, log_space : bool = True):

        if adj.dim() == 2:
            adj = adj.unsqueeze(0)

        assert num_iters > 0
        adj = F.relu(adj)

        if log_space:
            # Normalize in log-space for better numerical stability
            log_adj = torch.log(adj + eps)

            for _ in range(num_iters):
                log_adj= log_adj - torch.logsumexp(log_adj, dim=2, keepdim=True)
                log_adj = log_adj - torch.logsumexp(log_adj, dim=1, keepdim=True)
            
            adj = log_adj.exp()

        else:

            for _ in range(num_iters):

                adj = adj / (adj.sum(dim=1, keepdim=True) + eps)
                adj = adj / (adj.sum(dim=2, keepdim=True) + eps)

        return adj

