import typing
import copy
from typing import Optional, Union, Sequence, Literal

import torch
from torch_geometric.nn import InnerProductDecoder
from torch_geometric.typing import OptTensor, Tensor
from torch_geometric.nn.norm import LayerNorm
from torch_geometric.utils import to_dense_adj, dense_to_sparse, to_dense_batch

from gnn_tracking.attention.equivariant_gat import EquivariantGAT
from gnn_tracking.conv.subgraph_conv import SubgraphGRNN
from gnn_tracking.activation.track_segmentation import GumbelEdgeRemover
from gnn_tracking.encoding.edge_decoder import TrackDecoder

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

class TdisGRNN(torch.nn.Module):

    def __init__(
            self,
            in_state_dim : int,
            out_state_dim : int,
            equivariant_edge_dim : int,
            num_subgraphs : int,
            num_iters : int = 1,
            hidden_state_mlp_dims : Optional[Union[int, torch.Tensor, Sequence[int]]] = None,
            attention_heads : int = 1,
            add_self_loops : bool = True,
            dropout : float = 0.05,
            bias: bool = True,
            residual: bool = False,
            ):
        
        super().__init__()

        assert num_iters > 0

        self.num_iters = num_iters
        self.grnn_layers = torch.nn.ModuleList()

        equivariant_conv_layers = []

        first_equivariant_layer = EquivariantGAT(
            in_state_dim,
            out_state_dim,
            equivariant_edge_dim,
            hidden_state_mlp_dims=hidden_state_mlp_dims,
            negative_slope=0.2,
            heads=attention_heads,
            add_self_loops=add_self_loops,
            dropout=dropout,
            bias=bias,
            residual=residual
        )
        equivariant_conv_layers.append(first_equivariant_layer)
        for _ in range(1, num_subgraphs):
            curr_layer = EquivariantGAT(
                out_state_dim,
                out_state_dim,
                equivariant_edge_dim,
                hidden_state_mlp_dims=hidden_state_mlp_dims,
                heads=attention_heads,
                add_self_loops=add_self_loops,
                negative_slope=0.2,
                dropout=dropout,
                bias=bias,
                residual=residual
            )
            equivariant_conv_layers.append(curr_layer)

        first_grnn_layer = SubgraphGRNN(
            in_state_dim,
            out_state_dim,
            num_subgraphs,
            equivariant_conv_layers,
            hidden_state_mlp_dims=hidden_state_mlp_dims,
        )
        self.grnn_layers.append(first_grnn_layer)
        for i in range(1, num_iters):

            curr_grnn = SubgraphGRNN(
                in_state_dim,
                out_state_dim,
                num_subgraphs,
                copy.deepcopy(equivariant_conv_layers),
                hidden_state_mlp_dims=hidden_state_mlp_dims,
            )
            self.grnn_layers.append(curr_grnn)

        self.layer_norm = LayerNorm(out_state_dim, mode='node')
        self.edge_decoder = TrackDecoder()
        self.segmentation = GumbelEdgeRemover()

        self.edge_classifier = InnerProductDecoder()


        self.reset_parameters()

    def reset_parameters(self):

        for l in self.grnn_layers:
            l.reset_parameters()

    def forward(
            self,
            x : Tensor,
            edge_index : Tensor,
            pos : Tensor,
            initial_nodes : Tensor,
            batch_size : Optional[int] = None,
            edge_attr : OptTensor = None,
            ):

        for i in range(self.num_iters):
            x = self.grnn_layers[i](x, edge_index, pos, initial_nodes, batch_size, edge_attr=edge_attr)
        return x
    
    # def decoder(
    #         self,
    #         z : Tensor,
    #         edge_index : Tensor,
    #         segment_to_tracks : bool = True, 
    #         output_type : Literal['probs', 'logits'] = 'probs',
    #         batch : OptTensor = None,
    #         as_one_hot : bool = False,
    #         temperature : Union[float, int] = 1,
    #         max_num_nodes : Optional[int] = None,
    #         batch_size : Optional[int] = None,
    #         ):
        
    #     # z = self.layer_norm(z)
    #     z_prime = self.edge_classifier(z, edge_index, sigmoid=False)

    #     return self.edge_decoder(
    #         z_prime,
    #         edge_index,
    #         temperature=temperature,
    #         output_type=output_type,
    #         hard=as_one_hot,
    #         batch=batch,
    #         max_num_nodes=max_num_nodes,
    #         batch_size=batch_size
    #     )


        if not segment_to_tracks:
            if output_type == 'probs':
                return torch.sigmoid(z_prime)
            return z_prime

        dense_adj = to_dense_adj(
            edge_index,
            edge_attr=z_prime,
            batch=batch,
            max_num_nodes=max_num_nodes,
            batch_size=batch_size
        )
        as_probs = output_type == 'probs'


        # x_dense, node_mask = to_dense_batch(z, batch, batch_size=batch_size)
        segmented_adj = self.segmentation(dense_adj, tau=temperature, hard=as_one_hot, as_probs=as_probs)
        assert isinstance(segmented_adj, Tensor)


        # if batch is not None:

        #     batch_idx = batch[edge_index[0]]  # Which graph each edge belongs to
        #     # Get local indices by subtracting the min index in each batch:
        #     local_src = edge_index[0] - (batch_idx * segmented_adj.size(1))
        #     local_tgt = edge_index[1] - (batch_idx * segmented_adj.size(1))

        #     # Pull out weights:
        #     out = segmented_adj[:,batch_idx, local_src, local_tgt]

        # else:
        out = segmented_adj[:,edge_index[0], edge_index[1]].view(-1)

        
        # _, out = dense_to_sparse(segmented_adj, node_mask)
        # out = segmented_adj[edge_index[0], edge_index[1]]
        return out

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}({self.in_channels}, '
            f'{self.out_channels}, equivariant_channels={self.equivariant_edge_dim}'
        )