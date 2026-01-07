

import math
import copy
from typing import Any, Literal, Sequence, Union, Optional, NamedTuple, Callable

import torch
from torch import Tensor
from torch_geometric.data import Data, EdgeAttr
from torch_geometric.transforms import BaseTransform
from gnn_tracking.transform.graph import NodeAttribute, EdgeFilter, EdgeFeaturizer

FeatureIndexDict = {
    'tdc' : 0,
    'ring' : 1,
    'plane' : 1
}

NUM_RINGS = 21

                
class AddEdgeFeature(BaseTransform):

    featurizer_fn: EdgeFeaturizer
    edge_attr_key: str


    def __init__(self, featurizer_func: EdgeFeaturizer, edge_index_key: str = 'edge_index', edge_attr_key: str = 'edge_attr'):
        self.featurizer_fn = featurizer_func
        self.edge_index_key = edge_index_key
        self.edge_attr_key = edge_attr_key

    def forward(self, data):

        assert isinstance(data.x, torch.Tensor)
        assert isinstance(data[self.edge_index_key], torch.Tensor)
        num_nodes = data.x.size(dim=0)
        num_edges = data[self.edge_index_key].size(dim=1)


        node_attributes = [
            NodeAttribute(
                ring=data.ring[i],
                pad=data.pad[i],
                plane=data.plane[i],
                tdc=data.tdc[i] 
            )
            for i in range(num_nodes)
        ]
        
        new_attr_lst = []

        for i in range(num_edges):

            src_node = data[self.edge_index_key][0, i].item()
            dst_node = data[self.edge_index_key][1, i].item()

            new_attr_lst.append(
                self.featurizer_fn(
                    node_attributes[src_node], node_attributes[dst_node]
                )
            )

        new_attr_tensor = torch.Tensor(new_attr_lst)

        if not hasattr(data, self.edge_attr_key):
            data[self.edge_attr_key] = new_attr_tensor
        else:
            data[self.edge_attr_key] = torch.stack([data[self.edge_attr_key], new_attr_tensor], dim=0)

        return data

        
class AddFeatureCurvature(BaseTransform):

    pass

class AddFeatureTDC(BaseTransform):

    pass

#TODO: Ensure it works with 4.7 Tesla
class AddKHopFakeEdges(BaseTransform):

    def __init__(self, k : int, edge_index_key: str = 'edge_index'):

        assert k > 0

        self.k = k
        self.edge_index_key = edge_index_key
    
    def forward(self, data) -> Any:

        edge_index = data[self.edge_index_key]
        new_edge_index = copy.deepcopy(edge_index)

        ring_subsets = [torch.argwhere(data.ring == i).view(-1).int() for i in range(NUM_RINGS)]

        for src_nodes in ring_subsets:

            curr_src = src_nodes
            curr_dst = torch.empty(1)

            for _ in range(self.k):

                curr_dst = edge_index[1, curr_src]
                curr_src = curr_dst
                fake_edges = torch.stack([src_nodes, curr_dst])
                new_edge_index = torch.cat([new_edge_index, fake_edges], dim=1)

        new_edge_index = torch.unique(new_edge_index, dim=1)
        data.fake_edge_index = new_edge_index
        return data
    

class AddTdisEdgeFeatures(BaseTransform):

    def __init__(self, use_fake_edge_index : bool = False, add_dist_feat : bool = True, add_direction_feat : bool = True, add_delta_tdc_plane_feat : bool = True):

        self.use_fake_edge_index = use_fake_edge_index
        self.add_dist_feat = add_dist_feat
        self.add_direction_feat = add_direction_feat
        self.add_delta_tdc_plane_feat = add_delta_tdc_plane_feat

    def forward(self, data: Any) -> Any:

        #Return early
        if not self.add_dist_feat and not self.add_delta_tdc_plane_feat:
            return data
        
        if self.use_fake_edge_index:
            edge_index = data.fake_edge_index
        else:
            edge_index = data.edge_index

        src_nodes = edge_index[0, :]
        dst_nodes = edge_index[1, :]

        edge_feats = []
        
        if self.add_direction_feat or self.add_dist_feat:

            src_x = data.pos_x[src_nodes]
            dst_x = data.pos_x[dst_nodes]

            src_y = data.pos_y[src_nodes]
            dst_y = data.pos_y[dst_nodes]

            src_z = data.pos_z[src_nodes]
            dst_z = data.pos_z[dst_nodes]

            delta_x = dst_x - src_x
            delta_y = dst_y - src_y
            delta_z = dst_z - src_z

            if self.add_dist_feat:

                distances = torch.sqrt(torch.square(delta_x) + torch.square(delta_y) + torch.square(delta_z)).view(-1).float()
                distances_mean = distances.mean(dim=0, keepdim=True)
                distances_std = distances.std(dim=0, keepdim=True)
                distances = (distances - distances_mean) / distances_std
                edge_feats.append(distances)

            if self.add_direction_feat:

                azimuthal_angles = torch.arctan(-delta_y / delta_x).view(-1).float()

                angles_mean = azimuthal_angles.mean(dim=0, keepdim=True)
                angles_std = azimuthal_angles.std(dim=0, keepdim=True)
                azimuthal_angles = (azimuthal_angles - angles_mean) / angles_std

                delta_z_mean = delta_z.mean(dim=0, keepdim=True)
                delta_z_std = delta_z.std(dim=0, keepdim=True)
                z_diffs = (delta_z - delta_z_mean) / delta_z_std

                edge_feats.append(azimuthal_angles)
                edge_feats.append(z_diffs)

        if self.add_delta_tdc_plane_feat:


            src_tdc = data.x[src_nodes, FeatureIndexDict['tdc']]
            dst_tdc = data.x[dst_nodes, FeatureIndexDict['tdc']]

            src_plane = data.pos_plane[src_nodes]
            dst_plane = data.pos_plane[dst_nodes]

            deltas = ((dst_tdc - src_tdc) * (dst_plane - src_plane)).view(-1).float()
            deltas_mean = deltas.mean(dim=0, keepdim=True)
            deltas_std = deltas.std(dim=0, keepdim=True)
            deltas = (deltas - deltas_mean) / deltas_std
            edge_feats.append(deltas)

        if self.use_fake_edge_index:
            data.fake_edge_attr = torch.stack(edge_feats, dim=1)
        else:
            data.edge_attr = torch.stack(edge_feats, dim=1)

        return data




        

        


            




        





def add_fake_k_hop_edges(edge_index : Tensor, ring_subsets : Sequence[Tensor], k : int):

    assert k > 1

    if len(ring_subsets) < NUM_RINGS - 1:
        err = f"Number of ring subsets must be in between {NUM_RINGS - 1} and {NUM_RINGS}"
        raise ValueError(err)
    
    if len(ring_subsets) == NUM_RINGS:
        ring_subsets = ring_subsets[:-1]

    new_edge_index = copy.deepcopy(edge_index)

    for src_nodes in ring_subsets:

        curr_src = src_nodes
        curr_dest = torch.empty(1)

        for _ in range(k):

            curr_dest = edge_index[1, curr_src]
            curr_src = curr_dest
            # print("dest shape: ", curr_dest.shape)
            fake_edges = torch.stack((src_nodes, curr_dest)).view(2, -1)
            # print("new edge index shape: ", new_edge_index.shape)
            # print("fake edges shape: ", fake_edges.shape)
            new_edge_index = torch.cat([new_edge_index, fake_edges], dim=1)

    new_edge_index = torch.unique(new_edge_index, dim=1)
    # print("original index shape: ", edge_index.shape)
    # print("new edge index shape: ", new_edge_index.shape)
    return new_edge_index