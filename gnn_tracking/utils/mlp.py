from typing import Optional, Union, Literal, Sequence

import torch
from torch import Tensor
from torch_geometric.nn.dense.linear import Linear

def mlp_constructor(in_dim : int,
            out_dim : int,
            hidden_dims : Optional[Union[int, Sequence[int], Tensor]] = None,
            output_activation : Literal['none', 'relu', 'sigmoid', 'softmax', 'tan'] = 'none'
            ) -> torch.nn.Sequential:
    
    if isinstance(hidden_dims, int):
        hidden_dims = [hidden_dims]

    if isinstance(hidden_dims, Tensor):
        hidden_dims = hidden_dims.detach().numpy().astype(int).tolist()

    if hidden_dims is None:
        hidden_dims = []

    assert isinstance(hidden_dims, list)
    layers = []
    prev_in_dim = in_dim

    for hidden_dim in hidden_dims:

        curr_in, curr_out = prev_in_dim, hidden_dim
        
        layers.append(Linear(curr_in, curr_out, bias=False, weight_initializer='glorot',))
        layers.append(torch.nn.ReLU())

        prev_in_dim = curr_out

    layers.append(Linear(prev_in_dim, out_dim, bias=False, weight_initializer='glorot',))

    if output_activation == 'relu':
        layers.append(torch.nn.ReLU())
    if output_activation == 'sigmoid':
        layers.append(torch.nn.Sigmoid())
    elif output_activation == 'softmax':
        layers.append(torch.nn.Softmax(-1))
    elif output_activation == 'tan':
        layers.append(torch.nn.Tanh())

    return torch.nn.Sequential(*layers)