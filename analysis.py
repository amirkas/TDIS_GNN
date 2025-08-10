
from typing import Dict, Set, Optional
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import networkx as nx
import numpy as np
from torch import Tensor
from torch_geometric.data import Data


def graph_intersection(G : nx.Graph, H : nx.Graph) -> nx.Graph:
    
    R = G.copy()
    R.remove_nodes_from(n for n in G if n not in H)
    R.remove_edges_from(e for e in G.edges if e not in H.edges)
    return R

class OutputGraphs:


    complete_graph : nx.DiGraph
    plane_graph_dict : Dict[int, Dict[str, nx.DiGraph]]
    graph_dict : Dict[int, nx.DiGraph]
    threshold : float

    def __init__(self, data : Data, pred_labels : Optional[Tensor]=None, truth_labels : Optional[Tensor]=None, threshold : float = 0.5):


        # print("pred labels: ", pred_labels)
        assert 0 <= threshold <= 1
        self.threshold = threshold
        self.graph_dict : Dict[int, nx.DiGraph]= dict()
        self.plane_graph_dict = {
            p : {
                'true_graph' : nx.DiGraph(),
                'pred_graph' : nx.DiGraph(),
                'whole_graph' : nx.DiGraph()
            } for p in range(0, 10)
        }

        if pred_labels is None:
            assert hasattr(data, 'predictions')
            assert isinstance(data.predictions, Tensor)
            self.pred_labels_arr = data.predictions.cpu().detach().numpy().astype(float)
        else:
            self.pred_labels_arr = pred_labels.cpu().detach().numpy().astype(float)

        if truth_labels is None:
            assert hasattr(data, 'edge_labels')
            assert isinstance(data.edge_labels, Tensor)
            self.truth_labels_arr = data.edge_labels.cpu().detach().numpy().astype(int)
        else:
            self.truth_labels_arr = truth_labels.cpu().detach().numpy().astype(int)

        self.complete_graph = nx.DiGraph()
        assert isinstance(data.num_nodes, int)

        assert isinstance(data.edge_index, Tensor)
        for i, (u, v) in enumerate(data.edge_index.T):

            u = int(u.item())
            v = int(v.item())
            edge = (u, v)

            u_track_num = data.track_number[u].item()
            u_pos = (data.pos_x[u].item(), data.pos_y[u].item(), data.pos_z[u].item())
            u_pos_2d = (data.pos_x[u].item(), data.pos_y[u].item())
            u_coord = (data.pos_ring[u].item(), data.pos_pad[u].item(), data.pos_plane[u].item())

            v_track_num = data.track_number[v].item()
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

            u_node_attr = {
                'euclidian_pos' : u_pos,
                'coord_pos' : u_coord,
                'two_dim_pos' : u_pos_2d,
                'track_number' : u_track_num
            }
            v_node_attr = {
                'euclidian_pos' : v_pos,
                'coord_pos' : v_coord,
                'two_dim_pos' : v_pos_2d,
                'track_number' : v_track_num
            }
            edge_attr = {'weight' : pred_label, 'true' : truth_label}
            
            if pred_label or truth_label:

                if u_plane == v_plane and u != v:
                    if truth_label == 1:
                        self.plane_graph_dict[u_plane]['true_graph'].add_node(u, **u_node_attr)
                        self.plane_graph_dict[u_plane]['true_graph'].add_node(v, **v_node_attr)
                        self.plane_graph_dict[u_plane]['true_graph'].add_edge(u, v, **edge_attr)
                    if pred_label > threshold:
                        self.plane_graph_dict[u_plane]['pred_graph'].add_node(u, **u_node_attr)
                        self.plane_graph_dict[u_plane]['pred_graph'].add_node(v, **v_node_attr)
                        self.plane_graph_dict[u_plane]['pred_graph'].add_edge(u, v, **edge_attr)

                    self.plane_graph_dict[u_plane]['whole_graph'].add_node(u, **u_node_attr)
                    self.plane_graph_dict[u_plane]['whole_graph'].add_node(v, **v_node_attr)
                    self.plane_graph_dict[u_plane]['whole_graph'].add_edge(u, v, **edge_attr)

                self.complete_graph.add_node(u, **u_node_attr)
                self.complete_graph.add_node(v, **v_node_attr)
                self.complete_graph.add_edge(u, v, **edge_attr)


    def plane_fig(self, plane : int, savefile : Optional[str] = None):

        fig, ax = plt.subplots()
        fig.set_dpi(300)
    
        plane_true_graph = nx.Graph(self.plane_graph_dict[plane]['true_graph'])
        plane_pred_graph = nx.Graph(self.plane_graph_dict[plane]['pred_graph'])
        plane_overlap_graph = graph_intersection(plane_true_graph, plane_pred_graph)
        plane_true_pos = nx.get_node_attributes(plane_true_graph, 'two_dim_pos')
        plane_pred_pos = nx.get_node_attributes(plane_pred_graph, 'two_dim_pos')
        plane_overlap_pos = nx.get_node_attributes(plane_overlap_graph, 'two_dim_pos')
        # for n, n_data in plane_graph.nodes(data=True):

        #     pos = n_data['two_dim_pos']
        #     if n in self.plane_graph_dict[plane]['true_nodes']:
        #         plane_true_pos[int(n)] = pos
        #     if n in self.plane_graph_dict[plane]['pred_nodes']:
        #         plane_pred_pos[int(n)] = pos
        #     if n in self.plane_graph_dict[plane]['overlapping_nodes']:
        #         plane_overlap_pos[int(n)] = pos

        # print("number of true-only edges: ", len(self.plane_graph_dict[plane]['true_edges']))
        # print("number of pred-only edges: ", len(self.plane_graph_dict[plane]['pred_edges']))
        # print("number of overlapping edges: ", len(self.plane_graph_dict[plane]['overlapping_edges']))

        nx.draw_networkx_edges(plane_true_graph, plane_true_pos, ax=ax, edge_color='blue', label='True-Only Edges', arrowstyle='-')
        nx.draw_networkx_edges(plane_pred_graph, plane_pred_pos, ax=ax, edge_color='red', label='Predicted-Only Edges', arrowstyle='-')
        nx.draw_networkx_edges(plane_overlap_graph, plane_overlap_pos, ax=ax, edge_color='green', label='True + Predicted Edges', arrowstyle='-')

        plt.title(f'True and Predicted edges for plane {plane} with threshold={self.threshold}')
        plt.legend()

        if savefile is not None:

            plt.savefig(savefile)

        plt.close()

        return fig 

    def plane_true_graph(self, plane : int, savefile : Optional[str] = None):
    
        plane_true_graph = nx.Graph(self.plane_graph_dict[plane]['true_graph'])
        plane_true_pos = nx.get_node_attributes(plane_true_graph, 'two_dim_pos')

        fig, ax = plt.subplots()
        fig.set_dpi(300)


        nx.draw_networkx_edges(plane_true_graph, plane_true_pos, ax=ax, edge_color='black', label='True-Only Edges', arrowstyle='-')

        plt.title(f'True edges for plane {plane} with threshold={self.threshold}')
        plt.legend()

        if savefile is not None:

            plt.savefig(savefile)

        plt.close()

        return fig

    def plane_predicted_graph(self, plane : int, savefile : Optional[str] = None):
    
        plane_pred_graph = nx.Graph(self.plane_graph_dict[plane]['pred_graph'])
        plane_pred_pos = nx.get_node_attributes(plane_pred_graph, 'two_dim_pos')

        fig, ax = plt.subplots()
        fig.set_dpi(300)

        nx.draw_networkx_edges(plane_pred_graph, plane_pred_pos, ax=ax, edge_color='black', label='Predicted-Only Edges', arrowstyle='-')

        plt.title(f'Predicted edges for plane {plane} with threshold={self.threshold}')
        plt.legend()

        if savefile is not None:

            plt.savefig(savefile)

        plt.close()

        return fig
            

    def overlapping_nodes(self, plane : int, savefile : Optional[str] = None):
        
        plane_graph = nx.Graph(self.plane_graph_dict[plane]['whole_graph'])

        positions = nx.get_node_attributes(plane_graph, 'two_dim_pos')

        fig, ax = plt.subplots()
        fig.set_dpi(300)

        nx.draw_networkx_nodes(plane_graph, positions, ax=ax, node_size=5, alpha=0.5)

        # plt.title(f'Predicted edges heatmap for plane {plane}')
        # sm = plt.cm.ScalarMappable(cmap=cmap)
        # sm.set_array(pred_edge_colors)
        # plt.colorbar(sm, ax=ax, label='Predicted Edge weight')

        if savefile is not None:

            plt.savefig(savefile)

        plt.close()

        return fig


    def plane_heatmap(self, plane : int, savefile : Optional[str] = None):


        plane_graph = nx.Graph(self.plane_graph_dict[plane]['whole_graph'])

        positions = nx.get_node_attributes(plane_graph, 'two_dim_pos')
        pred_edge_colors = [w for w in nx.get_edge_attributes(plane_graph, 'weight').values()]
        print(max(pred_edge_colors), min(pred_edge_colors))
        cmap = plt.cm.viridis_r

        fig, ax = plt.subplots()
        fig.set_dpi(300)

        nx.draw_networkx_edges(plane_graph, positions, ax=ax, edge_color=pred_edge_colors, edge_cmap=cmap, edge_vmin=min(pred_edge_colors), edge_vmax=max(pred_edge_colors))

        plt.title(f'Predicted edges heatmap for plane {plane}')
        sm = plt.cm.ScalarMappable(cmap=cmap)
        sm.set_array(pred_edge_colors)
        plt.colorbar(sm, ax=ax, label='Predicted Edge weight')


        if savefile is not None:

            plt.savefig(savefile)

        plt.close()

        return fig
    
    def get_purity_and_eff(self, threshold : float = 0.5, purity_savefile : Optional[str] = None, eff_savefile : Optional[str] = None):

        predicted_edges = [(u, v) for (u, v, e_data) in self.complete_graph.edges(data=True) if e_data['weight'] >= threshold]
        true_edges = [(u, v) for (u, v, e_data) in self.complete_graph.edges(data=True) if e_data['true'] == 1]

        predicted_subgraph = nx.edge_subgraph(self.complete_graph, predicted_edges)
        true_subgraph = nx.edge_subgraph(self.complete_graph, true_edges)

        predicted_track_node_sets = [track for track in nx.connected.connected_components(nx.Graph(predicted_subgraph))]
        true_track_node_sets = [track for track in nx.connected.connected_components(nx.Graph(true_subgraph))]
        true_track_subgraphs = [nx.subgraph(true_subgraph, true_nodes) for true_nodes in true_track_node_sets]
        true_track_dict = {}
        for true_subgraph in true_track_subgraphs:
            track_num = list(nx.get_node_attributes(true_subgraph, 'track_number').values())[0]
            true_track_dict[track_num] = true_subgraph

        pred_purities = []
        pred_track_nums = set([])


        for pred_nodes in predicted_track_node_sets:

            pred_subgraph = nx.subgraph(predicted_subgraph, pred_nodes)
            track_nums = np.array([t for t in nx.get_node_attributes(pred_subgraph, 'track_number').values()])

            vals, counts = np.unique(track_nums, return_counts=True)
            pred_purities.append(max(counts) / len(track_nums))

            max_cnt_idx = np.argmax(counts)
            assigned_track_num = vals[max_cnt_idx]
            pred_track_nums.add(assigned_track_num)

        # if savefile is not None:

        #     pdf_path = Path(savefile)
        #     if pdf_path.exists():
        #         pdf_path.unlink()

        #     pdf = PdfPages(pdf_path, keep_empty=True)

        efficiency = len(pred_track_nums) / len(list(true_track_dict.keys()))

        # print("purity list length: ", len(pred_purities))
        # print("efficiency: ", efficiency)

        fig_purity, ax_purity = plt.subplots()
        fig_purity.set_dpi(300)
        ax_purity.set_title(f'Purity at threshold = {threshold}')
        ax_purity.set_xlabel('Purity')
        ax_purity.set_ylabel('Counts')
        ax_purity.hist(pred_purities, bins=100, density=True)

        if purity_savefile is not None:

            plt.savefig(purity_savefile)
            # pdf.savefig(fig_purity)

        plt.show()
        plt.close()

        fig_eff, ax_eff = plt.subplots()
        fig_eff.set_dpi(300)
        ax_eff.set_title(f'Efficiency at threshold = {threshold}')
        ax_eff.set_xlabel('Efficiency')
        ax_eff.set_ylabel('Counts')
        ax_eff.hist([efficiency], bins=50, label=f'efficiency={efficiency:3f}')
        fig_eff.legend()

        if eff_savefile is not None:
            # pdf.savefig(fig_eff)
            plt.savefig(eff_savefile)

        plt.close()

        return fig_purity, fig_eff

    def node_degree_lst(self, plane : int):

        plane_pred_graph = nx.Graph(self.plane_graph_dict[plane]['pred_graph'])
        return list(plane_pred_graph.degree())

    

        







            



        



                

        

    





            
            
        





        

        







