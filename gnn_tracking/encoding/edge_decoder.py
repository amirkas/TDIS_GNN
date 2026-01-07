import typing
import time
import copy
from typing import Optional, Union, Sequence, TypeAlias, Literal

import torch
import torch.nn.functional as F
from torch_geometric.nn import InnerProductDecoder, MLP
from torch_geometric.typing import OptTensor, Tensor
from torch_geometric.nn.inits import constant, glorot
from torch_geometric.utils import to_dense_adj, degree, softmax, dense_to_sparse, unbatch, unbatch_edge_index, index_to_mask, to_edge_index
from torch_geometric.nn.pool import EdgePooling

from gnn_tracking.activation.track_segmentation import GumbelEdgeRemover
from gnn_tracking.encoding.utils import SinkhornKnopp

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload


class EdgeDecoder(torch.nn.Module):

    def __init__(self):

        super().__init__()


class SimpleEdgeDecoder(EdgeDecoder):

    def __init__(self):

        super().__init__()
        self.inner_product_decoder = InnerProductDecoder()

    def forward(self, z : Tensor, edge_index : Tensor, sigmoid : bool = True):

        return self.inner_product_decoder(z, edge_index, sigmoid=sigmoid)
    

class NormalizedGumbelEdgeDecoder(EdgeDecoder):


    def __init__(self, out_channels : int):

        super().__init__()

        self.inner_product_decoder = InnerProductDecoder()
        self.sinkhorn = SinkhornKnopp()
        self.reset_parameters()

    def forward(
            self,
            z : Tensor,
            edge_index : Tensor,
            dummy_edge_index : Tensor,
            sample_direction : Literal['incoming', 'outgoing'] = 'outgoing',
            tau : float = 1,
            hard : bool = False,
            batch : OptTensor = None,
            batch_size : Optional[int] = None,
            max_num_nodes: Optional[int] = None,
            num_norm_iters : int = 50,
            ):

        # Calculate edge-level probabilities using the InnerProductDecoder
        p = self.inner_product_decoder(z, dummy_edge_index, sigmoid=False)

        # Convert edge index + logits to a dense adjacency matrix
        adj = to_dense_adj(dummy_edge_index, batch=batch, edge_attr=p, batch_size=batch_size, max_num_nodes=max_num_nodes) 

        # Get mask of all candidate edges + edges to/from dummy node
        dummy_mask = adj != 0
        
        # Normalize to double stochastic matrix using the sinkhorn-knopp algorithm
        norm_adj = self.sinkhorn(adj, num_iters=num_norm_iters)

        # Choose the dimension to sample from
        sample_dim = 1 if sample_direction == 'outgoing' else 2

        assert isinstance(norm_adj, Tensor)

        #Add small value for numerical stability when taking the logarithm of the adjacency matrix
        norm_adj = norm_adj + 1e-10

        # Fill all edges NOT in the mask with a small number as the 
        # Gumbel Softmax operation uses these as exponents.
        # To make these values have ~0 probability, we want a small exponent. 
        norm_adj = norm_adj.masked_fill(~dummy_mask, 1e-10)

        # The gumbel softmax operation expects the log probabilities as input
        log_norm_adj = torch.log(norm_adj)

        # Gumbel Softmax expects the unnormalized log probabilities.
        sampled_adj = F.gumbel_softmax(log_norm_adj, tau=tau, hard=hard, dim=sample_dim)
        
        # Only return the probabilities for the original candidate edges - not dummy edges
        return sampled_adj[:, edge_index[0], edge_index[1]].view(-1)

        
    def reset_parameters(self):
        pass



SegmentationOutputType : TypeAlias = Literal['probs', 'logits']

class TrackDecoder(EdgeDecoder):
            
    def __init__(self, use_mlp : bool = False, mlp_hidden_dims : Optional[Union[int, torch.Tensor, Sequence[int]]] = [8, 8]):

        super().__init__()
        self.inner_product_decoder = InnerProductDecoder()
        self.segmentation = GumbelEdgeRemover()
        self.use_mlp = use_mlp
        if use_mlp:
            if mlp_hidden_dims is None:
                mlp_dims = [1, 1]
            elif isinstance(mlp_hidden_dims, int):
                mlp_dims = [1, mlp_hidden_dims, 1]
            elif isinstance(mlp_hidden_dims, torch.Tensor):
                mlp_dims = [1] + mlp_hidden_dims.detach().numpy().astype(int).tolist() + [1]
            else:
                assert isinstance(mlp_hidden_dims, list)
                mlp_dims = [1] + mlp_hidden_dims + [1]
            self.mlp = MLP(mlp_dims, act=None, norm=None, bias=False)
        else:
            self.mlp = None

        self.reset_parameters()

    def forward(
            self, 
            z : Tensor,
            edge_index : Tensor,
            temperature : float = 1.0,
            output_type : SegmentationOutputType = 'probs',
            reverse_direction : bool = False,
            hard : bool = False,
            batch : OptTensor = None,
            max_num_nodes : Optional[int] = None,
            batch_size : Optional[int] = None,
        ):
        
        z_prime = self.inner_product_decoder(z, edge_index, sigmoid=False)
        if self.mlp is not None:
            z_prime = torch.nn.functional.tanh(self.mlp(z_prime.view(-1, 1))).view(-1)

        dense_adj = to_dense_adj(
            edge_index,
            edge_attr=z_prime,
            batch=batch,
            max_num_nodes=max_num_nodes,
            batch_size=batch_size
        )

        as_probs = output_type == 'probs'
        segmented_adj = self.segmentation(dense_adj, tau=temperature, as_probs=as_probs, hard=hard, reverse_direction=reverse_direction)

        assert isinstance(segmented_adj, Tensor)
        out = segmented_adj[:,edge_index[0], edge_index[1]].view(-1)

        return out
    
    def reset_parameters(self):


        if self.mlp is not None:
            self.mlp.reset_parameters()

        
class EdgePoolingDecoder(torch.nn.Module):
    pass
    

        

  