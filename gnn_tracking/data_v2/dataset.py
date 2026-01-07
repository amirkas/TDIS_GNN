import os
import multiprocessing
import pickle
import logging
from pprint import pformat
from typing import Callable, NamedTuple, Union, Optional

import torch
from torch_geometric.data import Dataset
from torch_geometric.utils import from_networkx

from gnn_tracking.data_v2.config import DataConfig
from gnn_tracking.data_v2.process_raw import process_events, build_hit_graph

logger = logging.getLogger()

DEFAULT_NODE_ATTRIBUTE_KEYS = ['tdc', 'ring', 'plane']
DEFAULT_EDGE_ATTRIBUTE_KEYS = []
TRUE_EDGE_KEY = ['true_edge']
    
def _raw_hits_to_graph(config, event_id: int, graph_path):

    hits_df = process_events(config, skip_tracks=event_id*config.multiplicity, num_tracks=config.multiplicity)

    graph = build_hit_graph(hits_df, config, event_id=event_id + 1)

    pickle.dump(graph, open(graph_path, 'wb'))


def _graph_to_data(graph_path, data_path, graph_transform=None, pre_transform=None, pre_filter=None, node_keys=DEFAULT_NODE_ATTRIBUTE_KEYS, edge_keys=DEFAULT_EDGE_ATTRIBUTE_KEYS):

    graph = pickle.load(open(graph_path, 'rb'))
    truth_graph = from_networkx(graph, group_edge_attrs=TRUE_EDGE_KEY)

    if graph_transform:
        graph = graph_transform(graph)

    from_networkx_kwargs = {}
    if len(node_keys) > 0:
        from_networkx_kwargs["group_node_attrs"] = node_keys
    if len(edge_keys) > 0:
        from_networkx_kwargs["group_edge_attrs"] = edge_keys
    
    data = from_networkx(graph, **from_networkx_kwargs)

    data.truth_edge_index = truth_graph.edge_index
    data.ring = truth_graph.ring
    data.plane = truth_graph.plane
    data.pad = truth_graph.pad
    data.tdc = truth_graph.tdc

    if pre_filter and not pre_filter(data):
        return

    if pre_transform:
        data = pre_transform(data)

    torch.save(data, data_path)



class TdisDataset(Dataset):

    def __init__(self, root, transform=None, pre_transform=None, pre_filter=None, graph_transform: Optional[Callable]=None, node_attr_keys=DEFAULT_NODE_ATTRIBUTE_KEYS, edge_attr_keys=DEFAULT_EDGE_ATTRIBUTE_KEYS, force_reload: bool = False):
        self.graph_transform = graph_transform
        self.node_attr_keys = node_attr_keys
        self.edge_attr_keys = edge_attr_keys
        self.pre_transform = pre_transform
        super().__init__(root, transform, pre_transform, pre_filter, force_reload=force_reload)
        # self.data_config = data_config

    @property
    def raw_file_names(self):
        return [f"event_{i}_graph.pickle" for i in range(1, 201)] # 3 -> 201

    @property
    def processed_file_names(self):
        return [f"event_{i}.pt" for i in range(1, 201)] #3 -> 201
    
    @property
    def raw_dir(self):
        return os.path.join(self.root, "graphs")
    
    @property
    def processed_dir(self):
        return os.path.join(self.root, "data")

    def download(self):

        total_events = 200 # 2 -> 200

        # raw_geant_file = "/global/cfs/cdirs/m3763/shujie/tdis/data/input/new_1.5T/g4sbsout_EPCEvents_900000.txt"


        

        # i = 0
        processes = []
        # while i < total_events:
        j = 0
        for i in range(0, 10):

            raw_geant_file = f"/global/cfs/cdirs/m3763/shujie/tdis/data/input/new_1.5T/g4sbsout_EPCEvents_9{i}0000.txt"
            config = DataConfig(geant_file=raw_geant_file)
            for k in range(20):
                graph_path = self.raw_paths[j]
                # graph_path = os.path.join(self.raw_dir, f"event_{i+1}_graph.pickle")
                proc = multiprocessing.Process(target=_raw_hits_to_graph, args=(config, k, graph_path), daemon=True)
                processes.append(proc)
                j += 1
        
        for proc in processes:
            proc.start()

        for proc in processes:
            proc.join()

    def process(self):

        processes = []
        for i, raw_path in enumerate(self.raw_paths, start=1):
            out_file = os.path.join(self.processed_dir, f'event_{i}.pt')
            processes.append(
                multiprocessing.Process(
                    target=_graph_to_data,
                    args=(
                        raw_path,
                        out_file,
                    ),
                    kwargs=(
                        {
                            "graph_transform": self.graph_transform,
                            "pre_transform": self.pre_transform,
                            "pre_filter": self.pre_filter,
                            "node_keys": self.node_attr_keys,
                            "edge_keys": self.edge_attr_keys
                        }
                        
                    ),
                    daemon=True
                )
            )
            
        for p in processes:
            p.start()

        for p in processes:
            p.join()

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        data = torch.load(os.path.join(self.processed_dir, f'event_{idx + 1}.pt'), weights_only=False)
        return data
    