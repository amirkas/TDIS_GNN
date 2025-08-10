import typing
import copy
from typing import Optional, Union, Sequence

import torch
from torch_geometric.nn import InnerProductDecoder
from torch_geometric.typing import OptTensor, Tensor

from gnn_tracking.activation.track_segmentation import HardEdgeRemover

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

class TrackDecoder(torch.nn.Module):
            

    def __init__(self):

        self.inner_product_decoder = InnerProductDecoder()

    def forward(
            self, 
            z : Tensor,
            edge_index : Tensor,
            training : bool = False,
            sigmoid : bool = True,
            batch : OptTensor = None,
            max_num_nodes : Optional[int] = None,
            batch_size : Optional[int] = None,
        ):
        
        z_prime = self.inner_product_decoder(z, edge_index, sigmoid=sigmoid)
        dense_adj = to_dense_adj(
            edge_index,
            edge_attr=z_prime,
            batch=batch,
            max_num_nodes=max_num_nodes,
            batch_size=batch_size
        )
        # x_dense, node_mask = to_dense_batch(z, batch, batch_size=batch_size)
        segmented_adj = HardEdgeRemover.apply(dense_adj)

        if batch is not None:

            batch_idx = batch[edge_index[0]]  # Which graph each edge belongs to
            # Get local indices by subtracting the min index in each batch:
            local_src = edge_index[0] - (batch_idx * segmented_adj.size(1))
            local_tgt = edge_index[1] - (batch_idx * segmented_adj.size(1))

            # Pull out weights:
            out = segmented_adj[:,batch_idx, local_src, local_tgt]

        else:
            out = segmented_adj[:,edge_index[0], edge_index[1]].view(-1)
        # _, out = dense_to_sparse(segmented_adj, node_mask)
        # out = segmented_adj[edge_index[0], edge_index[1]]
        return out