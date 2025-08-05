import typing

from typing import Optional, Union, Tuple, Sequence

import torch
import torch.nn.functional as F
from torch.nn import Parameter
from torch import Tensor
from torch_geometric.nn import MessagePassing, MLP
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.nn.norm import LayerNorm
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import (
    Adj,
    NoneType,
    OptTensor,
    PairTensor,
    SparseTensor,
    torch_sparse,
)
from torch_geometric.utils import (
    add_self_loops,
    is_torch_sparse_tensor,
    remove_self_loops,
    softmax,
)
from torch_geometric.utils.sparse import set_sparse_value

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

class EquivariantGAT(MessagePassing):

    def __init__(
            self,
            in_state_dim : int,
            out_state_dim : int,
            equivariant_edge_dim : int,
            heads: int = 1,
            concat: bool = False,
            # edge_attr_dim : Optional[int] = None,
            hidden_state_mlp_dims : Optional[Union[int, torch.Tensor, Sequence[int]]] = None,
            add_self_loops : bool = True,
            dropout : float = 0.0,
            negative_slope: float = 0.2,
            bias: bool = True,
            share_weights: bool = False,
            fill_value: Union[float, Tensor, str] = 'mean',
            residual: bool = False,
            ):

        super().__init__(node_dim=0)

        assert in_state_dim > 0
        assert out_state_dim > 0
        assert equivariant_edge_dim >= 0
        # if isinstance(edge_attr_dim, int):
        #     assert edge_attr_dim >= 0
        assert 0.0 <= dropout <= 1.0
        assert negative_slope >= 0

        self.in_state_dim = in_state_dim
        self.out_state_dim = out_state_dim
        self.equivariant_edge_dim = equivariant_edge_dim
        self.add_self_loops = add_self_loops
        # self.edge_attr_dim = edge_attr_dim
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.concat = concat
        self.fill_value = fill_value
        self.heads = heads
        self.share_weights = share_weights

        if hidden_state_mlp_dims is None:
            mlp_dims = [in_state_dim, heads * out_state_dim]
        elif isinstance(hidden_state_mlp_dims, int):
            mlp_dims = [in_state_dim, hidden_state_mlp_dims, heads * out_state_dim]
        elif isinstance(hidden_state_mlp_dims, torch.Tensor):
            mlp_dims = [in_state_dim] + hidden_state_mlp_dims.detach().numpy().astype(int).tolist() + [heads * out_state_dim]
        else:
            assert isinstance(hidden_state_mlp_dims, list)
            mlp_dims = [in_state_dim] + hidden_state_mlp_dims + [heads * out_state_dim]

        self.node_encoder_l : MLP = MLP(mlp_dims, act=None, norm=None, bias=False)
        if share_weights:
            self.node_encoder_r : MLP = self.node_encoder_l
        else:
            self.node_encoder_r : MLP = MLP(mlp_dims, act=None, norm=None, bias=False)
        self.equivariant_att_mlp  : MLP = MLP([equivariant_edge_dim, heads * out_state_dim], act=None, norm=None, bias=False)

        if bias:
            self.bias = Parameter(torch.empty(out_state_dim))
        else:
            self.register_parameter('bias', None)

        self.att = Parameter(torch.empty(1, heads, out_state_dim))

        total_out_channels = out_state_dim * (heads if concat else 1)

        if residual:
            self.res = Linear(
                in_state_dim,
                total_out_channels,
                bias=False,
                weight_initializer='glorot',
            )
        else:
            self.register_parameter('res', None)

        self.reset_parameters()

    @overload
    def forward(
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        pos : Tensor,
        edge_attr: OptTensor = None,
        return_attention_weights: NoneType = None,
    ) -> Tensor:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Tensor,
        pos : Tensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: SparseTensor,
        pos : Tensor,
        edge_attr: OptTensor = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, SparseTensor]:
        pass

    def forward(  # noqa: F811
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        pos : Tensor,
        edge_attr: OptTensor = None,
        return_attention_weights: Optional[bool] = None,
    ) -> Union[
            Tensor,
            Tuple[Tensor, Tuple[Tensor, Tensor]],
            Tuple[Tensor, SparseTensor],
    ]:
    
        H, C = self.heads, self.out_state_dim

        res: Optional[Tensor] = None

        x_l: OptTensor = None
        x_r: OptTensor = None
        if isinstance(x, Tensor):
            assert x.dim() == 2

            if self.res is not None:
                res = self.res(x)

            x_l = self.node_encoder_l(x).view(-1, H, C)
            if self.share_weights:
                x_r = x_l
            else:
                x_r = self.node_encoder_r(x).view(-1, H, C)
        else:
            x_l, x_r = x[0], x[1]
            assert x[0].dim() == 2

            if x_r is not None and self.res is not None:
                res = self.res(x_r)

            x_l = self.node_encoder_l(x_l).view(-1, H, C)
            if x_r is not None:
                x_r = self.node_encoder_r(x_r).view(-1, H, C)

        assert x_l is not None
        assert x_r is not None

        if self.add_self_loops:
            if isinstance(edge_index, Tensor):
                num_nodes = x_l.size(0)
                if x_r is not None:
                    num_nodes = min(num_nodes, x_r.size(0))
                edge_index, edge_attr = remove_self_loops(
                    edge_index, edge_attr)
                edge_index, edge_attr = add_self_loops(
                    edge_index, edge_attr, fill_value=self.fill_value,
                    num_nodes=num_nodes)
            elif isinstance(edge_index, SparseTensor):
                if self.edge_dim is None:
                    edge_index = torch_sparse.set_diag(edge_index)
                else:
                    raise NotImplementedError(
                        "The usage of 'edge_attr' and 'add_self_loops' "
                        "simultaneously is currently not yet supported for "
                        "'edge_index' in a 'SparseTensor' form")

        # edge_updater_type: (x: PairTensor, edge_attr: Tensor, pos : Tensor)
        alpha = self.edge_updater(edge_index, x=(x_l, x_r), edge_attr=edge_attr, pos=pos)
        
        # propagate_type: (x: PairTensor, alpha: Tensor)
        out = self.propagate(edge_index, x=(x_l, x_r), alpha=alpha)

        if self.concat:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias

        if isinstance(return_attention_weights, bool):
            if isinstance(edge_index, Tensor):
                if is_torch_sparse_tensor(edge_index):
                    # TODO TorchScript requires to return a tuple
                    adj = set_sparse_value(edge_index, alpha)
                    return out, (adj, alpha)
                else:
                    return out, (edge_index, alpha)
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout='coo')
        else:
            return out

    def edge_update(
            self,
            x_j : Tensor, x_i : Tensor,
            index : Tensor,
            pos_j : Tensor, pos_i : Tensor,
            edge_attr : Tensor,
            ptr : OptTensor,
            dim_size : Optional[int]):
        
        # x = x_i + x_j
        H, C = self.heads, self.out_state_dim

        # equivariant_x = self.equivariant_feature(pos_i, pos_j)
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, 1)
        equivariant_att = self.equivariant_att_mlp(edge_attr).view(-1, H, C)

        equiv_att = F.leaky_relu(equivariant_att, self.negative_slope)
        alpha = (equiv_att * self.att).sum(dim=-1)
        
        alpha = softmax(alpha, index, ptr, dim_size)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha
    
    def reset_parameters(self) -> None:
        super().reset_parameters()
        
        self.node_encoder_l.reset_parameters()
        self.node_encoder_r.reset_parameters()
        self.equivariant_att_mlp.reset_parameters()

        if self.res is not None:
            self.res.reset_parameters()
        glorot(self.att)
        # glorot(self.node_encoder_l)
        # glorot(self.node_encoder_r)
        # glorot(self.equivariant_att_mlp)
        glorot(self.bias)

    def message(self, x_j: Tensor, alpha: Tensor) -> Tensor:
        return x_j * alpha.unsqueeze(-1)

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}({self.in_channels}, '
            f'{self.out_channels}, equivariant_channels={self.equivariant_edge_dim}'
        )