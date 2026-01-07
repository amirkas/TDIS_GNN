import typing
import copy
from typing import Optional, Union, Sequence

import torch
from torch_geometric.nn import InnerProductDecoder
from torch_geometric.typing import OptTensor, Tensor
from torch_geometric.utils import to_dense_adj, dense_to_sparse, to_dense_batch

from gnn_tracking.attention.equivariant_gat import EquivariantGAT
from gnn_tracking.conv.subgraph_conv import SubgraphGRNN
from gnn_tracking.activation.track_segmentation import HardEdgeRemover

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

class TdisEquivGNN(torch.nn.Module):

    def __init__(
            self,
            in_state_dim : int,
            out_state_dim : int,
            equivariant_edge_dim : int,
            num_iters : int = 1,
            hidden_state_mlp_dims : Optional[Union[int, torch.Tensor, Sequence[int]]] = None,
            attention_heads : int = 1,
            dropout : float = 0.05,
            bias: bool = True,
            residual: bool = False,
            ):
        
        super().__init__()

        assert num_iters > 0

        self.num_iters = num_iters
        self.equivariant_layers = torch.nn.ModuleList()

        first_equivariant_layer = EquivariantGAT(
            in_state_dim,
            out_state_dim,
            equivariant_edge_dim,
            hidden_state_mlp_dims=hidden_state_mlp_dims,
            negative_slope=0.5,
            heads=attention_heads,
            dropout=dropout,
            bias=bias,
            residual=residual
        )
        self.equivariant_layers.append(first_equivariant_layer)
        for _ in range(1, num_iters):
            curr_layer = EquivariantGAT(
                out_state_dim,
                out_state_dim,
                equivariant_edge_dim,
                hidden_state_mlp_dims=hidden_state_mlp_dims,
                heads=attention_heads,
                negative_slope=0.5,
                dropout=dropout,
                bias=bias,
                residual=residual
            )
            self.equivariant_layers.append(curr_layer)

        self.edge_classifier = InnerProductDecoder()

        self.reset_parameters()

    def reset_parameters(self):

        for l in self.equivariant_layers:
            l.reset_parameters()

    def forward(
            self,
            x : Tensor,
            edge_index : Tensor,
            pos : Tensor,
            edge_attr : OptTensor = None,
            ):

        for i in range(self.num_iters):
            x = self.equivariant_layers[i](x, edge_index, pos, edge_attr=edge_attr)
        return x
    
    def decoder(
            self,
            z : Tensor,
            edge_index : Tensor,
            sigmoid : bool = True,
            batch : OptTensor = None,
            training : bool = False,
            max_num_nodes : Optional[int] = None,
            batch_size : Optional[int] = None,
            ):
        
        z_prime = self.edge_classifier(z, edge_index, sigmoid=sigmoid)
        dense_adj = to_dense_adj(
            edge_index,
            edge_attr=z_prime,
            batch=batch,
            max_num_nodes=max_num_nodes,
            batch_size=batch_size
        )
        # x_dense, node_mask = to_dense_batch(z, batch, batch_size=batch_size)
        segmented_adj = HardEdgeRemover.apply(dense_adj)

        if segmented_adj.dim() > 2:
            out = segmented_adj[:,edge_index[0], edge_index[1]].view(-1)
        else:

            out = segmented_adj[edge_index[0], edge_index[1]].view(-1)

        return out

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}({self.in_channels}, '
            f'{self.out_channels}, equivariant_channels={self.equivariant_edge_dim}'
        )