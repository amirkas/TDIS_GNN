import typing
from typing import Optional, Union, Sequence, Union, TypeAlias, List
import copy

import torch
import torch.nn.functional as F
from torch_geometric.nn import MLP
from torch_geometric.nn.norm import LayerNorm
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot
from torch_geometric.typing import OptTensor, Tensor
from torch_geometric.utils import k_hop_subgraph

from gnn_tracking.attention.equivariant_gat import EquivariantGAT

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

NodeList : TypeAlias = Union[int, List[int], Tensor]

class SubgraphGRNN(torch.nn.Module):

    def __init__(
            self,
            in_state_dim : int,
            out_state_dim : int,
            num_subgraphs : int,
            conv_layers : Union[torch.nn.Module, Sequence[torch.nn.Module]],
            # edge_attr_dim : Optional[int] = None,
            hidden_state_mlp_dims : Optional[Union[int, torch.Tensor, Sequence[int]]] = None,
            ):
        
        super().__init__()

        assert num_subgraphs > 0

        self.num_subgraphs = num_subgraphs
        if isinstance(conv_layers, list):
            assert len(conv_layers) == self.num_subgraphs, (
                "If provided as a list, the number of convolutional layers "
                "Must match the number of subgraphs"
            )
            self.sub_layers = torch.nn.ModuleList(conv_layers)
        else:
            assert isinstance(conv_layers, torch.nn.Module)
            self.sub_layers = torch.nn.ModuleList([copy.deepcopy(conv_layers) for i in range(self.num_subgraphs)])

        self.in_state_dim = in_state_dim
        self.out_state_dim = out_state_dim

        self.input_gate_layer_norm = LayerNorm(out_state_dim)
        self.forget_gate_layer_norm = LayerNorm(out_state_dim)
        self.output_gate_layer_norm = LayerNorm(out_state_dim)

        if hidden_state_mlp_dims is None:
            mlp_dims = [in_state_dim,  out_state_dim]
        elif isinstance(hidden_state_mlp_dims, int):
            mlp_dims = [in_state_dim, hidden_state_mlp_dims, out_state_dim]
        elif isinstance(hidden_state_mlp_dims, torch.Tensor):
            mlp_dims = [in_state_dim] + hidden_state_mlp_dims.detach().numpy().astype(int).tolist() + [out_state_dim]
        else:
            assert isinstance(hidden_state_mlp_dims, list)
            mlp_dims = [in_state_dim] + hidden_state_mlp_dims + [out_state_dim]

        self.node_encoder : MLP = MLP(mlp_dims, act=None, norm='layer_norm', bias=False)
 
        # self.sub_layers = torch.nn.ModuleList()
        # first_layer = EquivariantGAT(
        #     in_state_dim,
        #     out_state_dim,
        #     equivariant_edge_dim,
        #     # edge_attr_dim=edge_attr_dim,
        #     hidden_state_mlp_dims=hidden_state_mlp_dims,
        #     negative_slope=0,
        #     dropout=dropout,
        #     bias=bias,
        #     residual=residual
        # )
        # self.sub_layers.append(first_layer)
        # for i in range(1, num_subgraphs):

        #     layer = EquivariantGAT(
        #         out_state_dim,
        #         out_state_dim,
        #         equivariant_edge_dim,
        #         # edge_attr_dim=edge_attr_dim,
        #         hidden_state_mlp_dims=hidden_state_mlp_dims,
        #         negative_slope=0,
        #         dropout=dropout,
        #         bias=bias,
        #         residual=residual
        #     )
        #     self.sub_layers.append(layer)

        self.input_state_W = Linear(out_state_dim, out_state_dim, bias=False, weight_initializer='glorot')
        self.input_hidden_W = Linear(out_state_dim, out_state_dim, bias=True, weight_initializer='glorot')

        self.forget_state_W = Linear(out_state_dim, out_state_dim, bias=False, weight_initializer='glorot')
        self.forget_hidden_W = Linear(out_state_dim, out_state_dim, bias=True, weight_initializer='glorot')

        self.output_state_W = Linear(out_state_dim, out_state_dim, bias=False, weight_initializer='glorot')
        self.output_hidden_W = Linear(out_state_dim, out_state_dim, bias=True, weight_initializer='glorot')

        self.cell_activation_state_W = Linear(out_state_dim, out_state_dim, bias=False, weight_initializer='glorot')
        self.cell_activation_hidden_W = Linear(out_state_dim, out_state_dim, bias=True, weight_initializer='glorot')

        self.tanh = torch.nn.Tanh()

        self.reset_parameters()

    def reset_parameters(self) -> None:
        
        for l in self.sub_layers:
        
            l.reset_parameters()

        self.node_encoder.reset_parameters()
        # glorot(self.node_encoder)
        
        self.input_state_W.reset_parameters()
        self.input_hidden_W.reset_parameters()
        self.forget_state_W.reset_parameters()
        self.forget_hidden_W.reset_parameters()
        self.output_state_W.reset_parameters()
        self.output_hidden_W.reset_parameters()
        self.cell_activation_state_W.reset_parameters()
        self.cell_activation_hidden_W.reset_parameters()

        self.input_gate_layer_norm.reset_parameters()
        self.forget_gate_layer_norm.reset_parameters()
        self.output_gate_layer_norm.reset_parameters()
        
        # torch.nn.init.constant_(self.forget_hidden_W.bias, 1.0)
        
    def forward(
            self,
            x : Tensor,
            edge_index : Tensor,
            pos : Tensor,
            initial_nodes : NodeList,
            batch_size : Optional[int] = None, 
            edge_attr : OptTensor = None):

        
        src_n = initial_nodes
        if isinstance(src_n, int):
            src_n = torch.Tensor([src_n]).int()
        elif isinstance(src_n, list):
            src_n = torch.Tensor(src_n).int()
        num_nodes = int(x.shape[0])
        
        # h_prev = torch.zeros((num_nodes, self.out_state_dim), requires_grad=True)
        h_prev = self.node_encoder(x)
        c_prev = torch.zeros_like(h_prev, requires_grad=True)

        # TODO: Switch from performing node encoding in equivariant conv to subgraph conv
        # TODO: Use 1-hop subgraph helper function from PyG

        residuals = []

        # residuals.append(h_prev)

        for i in range(self.num_subgraphs):

            subset, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
                node_idx=src_n,
                num_hops=1,
                edge_index=edge_index,
                num_nodes=num_nodes,
                flow='source_to_target',
                directed=True
            )
            # print("sub edge index shape: ", sub_edge_index.shape)
            # print("source nodes shape: ", src_n.shape)

            dst_n = torch.unique(edge_index[1, src_n])
            sub_edge_attr = None
            if edge_attr is not None:
                sub_edge_attr = edge_attr[edge_mask]
            
            curr_layer = self.sub_layers[i]

            out = curr_layer(x, sub_edge_index, pos, edge_attr=sub_edge_attr)

            x = out
            input_gate = torch.nn.functional.sigmoid(self.input_gate_layer_norm(self.input_state_W(x) + self.input_hidden_W(h_prev)))
            forget_gate = torch.nn.functional.sigmoid(self.forget_gate_layer_norm(self.forget_state_W(x) + self.forget_hidden_W(h_prev)))
            output_gate = torch.nn.functional.sigmoid(self.output_gate_layer_norm(self.output_state_W(x) + self.output_hidden_W(h_prev)))

            cell_activation = F.tanh(self.cell_activation_state_W(x) + self.cell_activation_hidden_W(h_prev))
            
            cell_state = (forget_gate * c_prev) + (input_gate * cell_activation)
            c_prev = cell_state
            
            x = output_gate * self.tanh(cell_state)
            h_prev = x

            src_n = dst_n

        return x

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}({self.in_channels}, '
            f'{self.out_channels}, equivariant_channels={self.equivariant_edge_dim}'
        )