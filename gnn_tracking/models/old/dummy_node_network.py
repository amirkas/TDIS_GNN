import typing
import copy
from typing import Optional, Union, Sequence, Literal

import torch
import torch.nn.functional as F
from torch_geometric.nn import InnerProductDecoder, GATv2Conv, MLP
from torch_geometric.typing import OptTensor, Tensor
from torch_geometric.utils import to_dense_adj, dense_to_sparse, to_dense_batch, k_hop_subgraph
from torch_geometric.nn.resolver import normalization_resolver

from gnn_tracking.attention.equivariant_gat import EquivariantGAT
from gnn_tracking.conv.subgraph_conv import SubgraphGRNN
from gnn_tracking.activation.track_segmentation import HardEdgeRemover

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload


def add_dummy_nodes(in_channels : int, x : Tensor, edge_index : Tensor, node_subsets : list[Tensor], add_dummy_sink_nodes : bool = True, add_dummy_source_nodes : bool = True):

    num_nodes = int(x.size(0))

    dummy_idx = num_nodes

    for node_set in node_subsets:

        x = torch.cat([x, torch.nn.Parameter(torch.empty(1, in_channels)), torch.nn.Parameter(torch.empty(1, in_channels))])
        
        if add_dummy_sink_nodes:
            dummy_sink_node_idx = torch.full_like(node_set, dummy_idx)
            dummy_out_edges = torch.stack([node_set, dummy_sink_node_idx]).view(2, -1)
            edge_index = torch.cat([edge_index, dummy_out_edges])
            dummy_idx += 1

        if add_dummy_source_nodes:
            dummy_source_node_idx = torch.full_like(node_set, dummy_idx)
            dummy_in_edges = torch.stack([dummy_source_node_idx, node_set]).view(2, -1)
            edge_index = torch.cat([edge_index, dummy_in_edges])
            dummy_idx += 1

    return x, edge_index

class DummyNodeNetwork(torch.nn.Module):

    def __init__(
            self,
            in_state_dim : int,
            out_state_dim : int,
            equivariant_edge_dim : int,
            num_iters : int = 1,
            node_encoder_hidden_activation : Optional[Literal['relu', 'tanh']] = None,
            node_encoder_output_activation : Optional[Literal['relu', 'tanh']] = None,
            hidden_state_mlp_dims : Optional[Union[int, torch.Tensor, Sequence[int]]] = None,
            attention_heads : int = 1,
            dropout : float = 0.05,
            bias: bool = True,
            residual: bool = False,
            ):
        

        super().__init__()

        assert num_iters > 0

        if hidden_state_mlp_dims is None:
            mlp_dims = [out_state_dim, out_state_dim]
        elif isinstance(hidden_state_mlp_dims, int):
            mlp_dims = [out_state_dim, hidden_state_mlp_dims, out_state_dim]
        elif isinstance(hidden_state_mlp_dims, torch.Tensor):
            mlp_dims = [out_state_dim] + hidden_state_mlp_dims.detach().numpy().astype(int).tolist() + [out_state_dim]
        else:
            assert isinstance(hidden_state_mlp_dims, list)
            mlp_dims = [out_state_dim] + hidden_state_mlp_dims + [out_state_dim]

        self.in_state_dim = in_state_dim
        self.out_state_dim = out_state_dim
        self.equivariant_edge_dim = equivariant_edge_dim

        self.num_iters = num_iters
        self.node_encoders = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()

        first_mlp_dim = copy.deepcopy(mlp_dims)
        first_mlp_dim[0] = in_state_dim

        for i in range(0, num_iters):
            if i == 0:
                node_encoder = MLP(first_mlp_dim, act=node_encoder_hidden_activation, norm=None, bias=False)
                # node_encoder = MLP(first_mlp_dim, act=None, norm=None, bias=False)
            else:
                node_encoder = MLP(mlp_dims, act=node_encoder_hidden_activation, norm=None, bias=False)
                # node_encoder = MLP(mlp_dims, act=None, norm=None, bias=False)
            curr_layer = GATv2Conv(
                out_state_dim,
                out_state_dim,
                heads=attention_heads,
                edge_dim=equivariant_edge_dim,
                negative_slope=0.5,
                dropout=dropout,
                bias=bias,
                residual=residual,
                concat=False
            )
            self.node_encoders.append(node_encoder)
            self.attention_layers.append(curr_layer)


        if node_encoder_output_activation == 'relu':
            self.node_output_act = torch.nn.ReLU()
        elif node_encoder_output_activation == 'tanh':
            self.node_output_act = torch.nn.Tanh()
        else:
            self.node_output_act = None

        self.edge_classifier = InnerProductDecoder()

        self.reset_parameters()

    def reset_parameters(self):

        for l in self.node_encoders:
            l.reset_parameters()

        for l in self.attention_layers:
            l.reset_parameters()

    def forward(
            self,
            x : Tensor,
            edge_index : Tensor,
            edge_attr : OptTensor = None
            ):
        
        # k = (NUM_RINGS // self.num_iters) + 1
        
        # edge_index_w_fake_edges = add_fake_k_hop_edges(edge_index, ring_subsets, k)

        for i in range(self.num_iters):
            x = self.node_encoders[i](x)
            x = self.attention_layers[i](x, edge_index, edge_attr=edge_attr)
            
        if self.node_output_act is not None:
            x = self.node_output_act(x)
        return x

