import copy
from typing import NamedTuple, Callable

from torch_geometric.transforms import BaseTransform
import networkx as nx

class NodeAttribute(NamedTuple):

    ring: int
    pad: int
    plane: int
    tdc: float

EdgeFilter = Callable[[NodeAttribute, NodeAttribute], bool]
EdgeFeaturizer = Callable[[NodeAttribute, NodeAttribute], float] 

class GraphTransform(BaseTransform):
    
    def __call__(self, graph: nx.Graph) -> nx.Graph:
        # Shallow-copy the data so that we prevent in-place data modification.
        return self.forward(copy.copy(graph))

    def forward(self, graph: nx.Graph) -> nx.Graph: # type: ignore
        raise NotImplemented
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}()'


class AddCandidateEdges(GraphTransform):

    filter_fn: EdgeFilter
    include_self_loops: bool

    def __init__(self, filter_func: EdgeFilter, include_self_loops: bool = False):
        self.filter_fn = filter_func
        self.include_self_loops = include_self_loops

    def forward(self, graph: nx.Graph):
        
        graph = graph.copy()

        num_nodes = graph.number_of_nodes()
        node_attributes = {node: NodeAttribute(ring=attr['ring'], pad=attr['pad'], plane=attr['plane'], tdc=attr['tdc']) for node, attr in graph.nodes(data=True)}
        
        for src_index in range(num_nodes):
            for dst_index in range(num_nodes):
                
                if not self.include_self_loops and src_index == dst_index:
                    continue

                if graph.has_edge(src_index, dst_index) and graph.get_edge_data(src_index, dst_index).get('true_edge', False):
                    continue

                if self.filter_fn(node_attributes[src_index], node_attributes[dst_index]):

                    graph.add_edge(src_index, dst_index, true_edge=0.0)

        return graph

class AddEdgeFeature(GraphTransform):

    featurizer_fn: EdgeFeaturizer
    edge_attr_key: str

    def __init__(self, featurizer_func: EdgeFeaturizer, edge_attr_key: str):
        self.featurizer_fn = featurizer_func
        self.edge_attr_key = edge_attr_key

    def forward(self, graph: nx.Graph):

        node_attributes = {node: NodeAttribute(ring=attr['ring'], pad=attr['pad'], plane=attr['plane'], tdc=attr['tdc']) for node, attr in graph.nodes(data=True)}
        
        for src, dst in graph.edges():

            new_edge_attr = self.featurizer_fn(node_attributes[src], node_attributes[dst])
            graph[src][dst][self.edge_attr_key] = new_edge_attr

        return graph


