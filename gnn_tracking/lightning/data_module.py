
from typing import Literal

from lightning import LightningDataModule
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose

from gnn_tracking.data_v2.dataset import TdisDataset, DEFAULT_NODE_ATTRIBUTE_KEYS, DEFAULT_EDGE_ATTRIBUTE_KEYS
from gnn_tracking.transform.edges import AddKHopFakeEdges, AddTdisEdgeFeatures, AddEdgeFeature, NodeAttribute
from gnn_tracking.transform.dummy import AddDummyNodes
from gnn_tracking.transform.graph import AddCandidateEdges, AddEdgeFeature

NUM_RINGS = 21
NUM_PADS = 122

def candidate_edge_filter(src_node_attr: NodeAttribute, dst_node_attr: NodeAttribute) -> bool:

    ring_diff = dst_node_attr.ring - src_node_attr.ring
    pad_diff = abs(dst_node_attr.pad - src_node_attr.pad) % NUM_PADS
    plane_diff = dst_node_attr.plane - src_node_attr.plane

    return (0 <= ring_diff <= 1) and (-1 <= pad_diff <= 1) and (-1 <= plane_diff <= 1)

def edge_featurizer_pad_diff(src_node_attr: NodeAttribute, dst_node_attr: NodeAttribute) -> float:

    pad_diff = abs(dst_node_attr.pad - src_node_attr.pad) % NUM_PADS

    return float(pad_diff) if dst_node_attr.pad <= src_node_attr.pad else -1.0 * float(pad_diff)
    

class TdisDataModule(LightningDataModule):

    def __init__(self, data_dir : str, num_iters : int, batch_size : int = 1, node_attr_keys: list[str] = DEFAULT_NODE_ATTRIBUTE_KEYS, edge_attr_keys: list[str] = DEFAULT_EDGE_ATTRIBUTE_KEYS, reload_data: bool = False):

        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size

        delta = 0 if NUM_RINGS % num_iters else 1
        k = NUM_RINGS // num_iters + delta
        self.graph_transform = Compose([AddCandidateEdges(filter_func=candidate_edge_filter), AddEdgeFeature(edge_featurizer_pad_diff, "pad_diff")])
        self.pre_transform = None
        self.transform = Compose([AddDummyNodes(3), AddKHopFakeEdges(k, edge_index_key='dummy_edge_index')])  # Temporarily removed: AddTdisEdgeFeatures(use_fake_edge_index=True)
        self.node_attr_keys = node_attr_keys
        self.edge_attr_keys = edge_attr_keys
        self.reload_data = reload_data

    def prepare_data(self) -> None:
        
        TdisDataset(
            root=self.data_dir,
            graph_transform=self.graph_transform,
            pre_transform=self.pre_transform,
            transform=self.transform,
            node_attr_keys=self.node_attr_keys,
            edge_attr_keys=self.edge_attr_keys,
            force_reload=self.reload_data
        )

    def setup(self, stage : str):

        dataset = TdisDataset(
            root=self.data_dir,
            graph_transform=self.graph_transform,
            pre_transform=self.pre_transform,
            transform=self.transform,
            node_attr_keys=self.node_attr_keys,
            edge_attr_keys=self.edge_attr_keys,
        )
        match stage:
            case 'fit':
                shuffled_dataset = dataset.shuffle(return_perm=False)
                assert isinstance(shuffled_dataset, Dataset)
                self.train_dataset = shuffled_dataset.index_select(slice(None, 160, None))
                self.valid_dataset = shuffled_dataset.index_select(slice(160, None, None))
                
            case 'test':
                self.test_dataset = dataset
            case 'predict':
                self.predict_dataset = dataset.index_select(slice(160, None, None))
            case _:
                raise ValueError(f"Stage must be on of ['fit', 'test', 'predict']. Got {stage}")
        
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=160)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size, num_workers=40)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=200)

    def predict_dataloader(self):
        return DataLoader(self.predict_dataset, batch_size=self.batch_size, num_workers=200)
            


        