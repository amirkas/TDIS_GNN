

import math
import copy
import networkx as nx
from typing import Any, Literal, Sequence, Union, Optional

import torch
from torch import Tensor
from torch_geometric.data import Data, EdgeAttr
from torch_geometric.transforms import BaseTransform
from torch_geometric.nn.inits import constant, glorot, zeros

from gnn_tracking.transform.graph import GraphTransform


class AddDummyNodes(BaseTransform, torch.nn.Module):


    def __init__(self, in_dim: int, add_dummy_sink_node: bool = True, add_dummy_source_node: bool = True):
        super().__init__()
        self.add_dummy_sink = add_dummy_sink_node
        self.add_dummy_source = add_dummy_source_node
        self.dummy_sink_node = torch.nn.Parameter(torch.empty(1, in_dim), requires_grad=True)
        self.dummy_source_node = torch.nn.Parameter(torch.empty(1, in_dim), requires_grad=True)

    def forward(self, data: Any): 

        feature_dim = data['x'].size(dim=1)
        num_nodes = data['x'].size(dim=0)

        node_tensor = torch.arange(0, num_nodes)
        
        new_node_id = num_nodes

        dummy_x = data.x.clone()
        dummy_edge_index = data.edge_index.clone()

        if self.add_dummy_sink:

            dummy_sink_node = torch.nn.Parameter(torch.empty(1, feature_dim), requires_grad=False)
            constant(dummy_sink_node, -1)

            sink_node_tensor = torch.full_like(node_tensor, new_node_id)

            dummy_sink_edge_index = torch.stack([node_tensor, sink_node_tensor], dim=0).view(2, -1)

            # print("dummy sink edge index shape: ", dummy_sink_edge_index.shape)
            # print("dummy edge index shape: ", dummy_edge_index.shape)

            dummy_x = torch.cat([dummy_x, dummy_sink_node], dim=0)
            dummy_edge_index = torch.cat([dummy_edge_index, dummy_sink_edge_index], dim=1)

            new_node_id += 1

        if self.add_dummy_source:

            dummy_source_node = torch.nn.Parameter(torch.empty(1, feature_dim), requires_grad=False)
            constant(dummy_source_node, -1)

            source_node_tensor = torch.full_like(node_tensor, new_node_id)

            
            dummy_source_edge_index = torch.stack([source_node_tensor, node_tensor], dim=0).view(2, -1)

            # print("dummy sink edge index shape: ", dummy_source_edge_index.shape)
            # print("dummy edge index shape: ", dummy_edge_index.shape)

            dummy_x = torch.cat([dummy_x, dummy_source_node], dim=0)
            dummy_edge_index = torch.cat([dummy_edge_index, dummy_source_edge_index], dim=1)

            new_node_id += 1 #Not really needed

        data.dummy_x = dummy_x
        data.dummy_edge_index = dummy_edge_index

        return data

    
