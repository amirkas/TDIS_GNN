
from typing import Dict, Set, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from torch import Tensor
from torch_geometric.data import Data


class OutputGraphs:


    complete_graph : nx.DiGraph
    edge_set_dict : Dict[int, Dict[str, Set]]
    graph_dict : Dict[int, nx.DiGraph]
    threshold : float

    def __init__(self, data : Data, pred_labels : Tensor, truth_labels : Tensor, threshold : float = 0.5):


        # print("pred labels: ", pred_labels)
        assert 0 <= threshold <= 1
        self.threshold = threshold
        self.graph_dict : Dict[int, nx.DiGraph]= dict()
        self.edge_set_dict = {
            p : {
                'true_edges' : set([]),
                'true_nodes' : set([]),
                'pred_edges' : set([]),
                'pred_nodes' : set([]),
                'overlapping_edges' : set([]),
                'overlapping_nodes' : set([]),
            } for p in range(0, 10)
        }

        self.pred_labels_arr = pred_labels.detach().numpy().astype(float)
        self.truth_labels_arr = truth_labels.detach().numpy().astype(int)
        

        self.complete_graph = nx.DiGraph()
        assert isinstance(data.num_nodes, int)

        assert isinstance(data.edge_index, Tensor)
        for i, (u, v) in enumerate(data.edge_index.T):

            u = int(u.item())
            v = int(v.item())
            edge = (u, v)

            u_pos = (data.pos_x[u].item(), data.pos_y[u].item(), data.pos_z[u].item())
            u_pos_2d = (data.pos_x[u].item(), data.pos_y[u].item())
            u_coord = (data.pos_ring[u].item(), data.pos_pad[u].item(), data.pos_plane[u].item())
            v_pos = (data.pos_x[v].item(), data.pos_y[v].item(), data.pos_z[v].item())
            v_pos_2d = (data.pos_x[v].item(), data.pos_y[v].item())
            v_coord = (data.pos_ring[v].item(), data.pos_pad[v].item(), data.pos_plane[v].item())
            u_plane = data.pos_plane[u].item()
            v_plane = data.pos_plane[v].item()

            # print("u_pos_2d: ", u_pos_2d)
            # print("u_plane: ", u_plane)

            pred_label = self.pred_labels_arr[i]
            truth_label = self.truth_labels_arr[i]
            # print(pred_label)
            
            if pred_label or truth_label:

                if u_plane == v_plane and u != v:
                    if pred_label > threshold and truth_label == 1:
                        self.edge_set_dict[u_plane]['overlapping_nodes'].add(u)
                        self.edge_set_dict[u_plane]['overlapping_nodes'].add(v)
                        self.edge_set_dict[u_plane]['overlapping_edges'].add(edge)
                    elif pred_label > threshold:
                        self.edge_set_dict[u_plane]['pred_nodes'].add(u)
                        self.edge_set_dict[u_plane]['pred_nodes'].add(v)
                        self.edge_set_dict[u_plane]['pred_edges'].add(edge)
                    elif truth_label == 1:
                        self.edge_set_dict[u_plane]['true_nodes'].add(u)
                        self.edge_set_dict[u_plane]['true_nodes'].add(v)
                        self.edge_set_dict[u_plane]['true_edges'].add(edge)

                self.complete_graph.add_node(u, euclidian_pos=u_pos, coord_pos=u_coord, two_dim_pos=u_pos_2d)
                self.complete_graph.add_node(v, euclidian_pos=v_pos, coord_pos=v_coord, two_dim_pos=v_pos_2d)
                self.complete_graph.add_edge(u, v, weight=pred_label)

        

        for plane, edge_dict in self.edge_set_dict.items():

            # if plane == 1:
            #     print(f"plane {plane} true only nodes:", self.edge_set_dict[plane]['pred_nodes'])
            #     print(f"plane {plane} predicted only nodes:", self.edge_set_dict[plane]['true_nodes'])
            #     print(f"plane {plane} overlapping nodes:", self.edge_set_dict[plane]['overlapping_nodes'])


            all_nodes = edge_dict['true_nodes'] | edge_dict['pred_nodes'] | edge_dict['overlapping_nodes']
            # all_edges = edge_dict['true_edges'] | edge_dict['pred_edges'] | edge_dict['overlapping_edges']
            plane_graph = nx.subgraph(self.complete_graph, all_nodes)

            # plane_graph = nx.DiGraph(all_edges)
            self.graph_dict[plane] = plane_graph

    def plane_fig(self, plane : int, savefile : Optional[str] = None):
    
        plane_graph = nx.Graph(self.graph_dict[plane])
        plane_true_pos = dict()
        plane_pred_pos = dict()
        plane_overlap_pos = dict()
        for n, n_data in plane_graph.nodes(data=True):

            pos = n_data['two_dim_pos']
            if n in self.edge_set_dict[plane]['true_nodes']:
                plane_true_pos[int(n)] = pos
            if n in self.edge_set_dict[plane]['pred_nodes']:
                plane_pred_pos[int(n)] = pos
            if n in self.edge_set_dict[plane]['overlapping_nodes']:
                plane_overlap_pos[int(n)] = pos

        print("number of true-only edges: ", len(self.edge_set_dict[plane]['true_edges']))
        print("number of pred-only edges: ", len(self.edge_set_dict[plane]['pred_edges']))
        print("number of overlapping edges: ", len(self.edge_set_dict[plane]['overlapping_edges']))

        nx.draw_networkx_edges(plane_graph, plane_true_pos, edgelist=self.edge_set_dict[plane]['true_edges'], edge_color='blue', label='True-Only Edges', arrowstyle='-')
        nx.draw_networkx_edges(plane_graph, plane_pred_pos, edgelist=self.edge_set_dict[plane]['pred_edges'], edge_color='red', label='Predicted-Only Edges', arrowstyle='-')
        nx.draw_networkx_edges(plane_graph, plane_overlap_pos, edgelist=self.edge_set_dict[plane]['overlapping_edges'], edge_color='green', label='True + Predicted Edges', arrowstyle='-')

        plt.title(f'True and Predicted edges for plane {plane} with threshold={self.threshold}')
        plt.legend()

        if savefile is not None:

            plt.savefig(savefile)

    def plane_heatmap(self, plane : int, savefile : Optional[str] = None):


        
        plane_graph = nx.Graph(self.graph_dict[plane])

        positions = nx.get_node_attributes(plane_graph, 'two_dim_pos')
        pred_edge_colors = [w for w in nx.get_edge_attributes(plane_graph, 'weight').values()]
        print(max(pred_edge_colors), min(pred_edge_colors))
        cmap = plt.cm.viridis_r

        fig, ax = plt.subplots()

        nx.draw_networkx_edges(plane_graph, positions, ax=ax, edge_color=pred_edge_colors, edge_cmap=cmap, edge_vmin=min(pred_edge_colors), edge_vmax=max(pred_edge_colors))

        plt.title(f'Predicted edges heatmap for plane {plane}')
        sm = plt.cm.ScalarMappable(cmap=cmap)
        sm.set_array(pred_edge_colors)
        plt.colorbar(sm, ax=ax, label='Predicted Edge weight')


        if savefile is not None:

            plt.savefig(savefile)

    

        







            



        



                

        

    





            
            
        





        

        







