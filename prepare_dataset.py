import os
import multiprocessing
from typing import Optional

import torch
import numpy as np
import pandas as pd
import networkx as nx
from torch_geometric.data import Dataset
from torch_geometric.utils import from_networkx


from graph_builder import create_data_graph, create_truth_graph

hitgraph_prefix = "/global/cfs/cdirs/m3763/shujie/tdis/data/1.5T_EPCEvents_901_920_mult500_ksmear1/hitgraph_event_"
hitgraph_suffix = ".npz"

raw_data = "/global/cfs/cdirs/m3763/shujie/tdis/data/input/new_1.5T_xyz/g4sbsout_EPCEvents_0.txt"

hitgraph_keys = {
    "event_id", "num_hits_per_graph", "track_number",
    "tdc", "plane", "ring", "pad", "X_scaled",
    "edges", "label"
}

dataframe_columns = ["track_number", "tdc", "ring", "pad", "plane", "event_id"]

def raw_hits_to_data(raw_hits_path, data_path):

    df = pd.read_csv(raw_hits_path)

    in_graph = create_data_graph(df)
    truth_graph = create_truth_graph(df)
    in_data = from_networkx(in_graph, group_node_attrs=['tdc', 'ring', 'plane'], group_edge_attrs=['delta_tdc', 'direction', 'dist'])
    truth_data = from_networkx(truth_graph)

    in_edge_index, truth_edge_index = in_data.edge_index, truth_data.edge_index
    input_edges, label_edges = in_edge_index.t(), truth_edge_index.t()

    num_nodes = in_graph.number_of_nodes()

    input_keys = input_edges[:, 0] * num_nodes + input_edges[:, 1]
    label_keys = label_edges[:, 0] * num_nodes + label_edges[:, 1]

    labels = torch.isin(input_keys, label_keys).float()

    in_data.edge_label_index = truth_data.edge_index
    in_data.edge_labels = labels

    torch.save(in_data, data_path)

class TdisDataset(Dataset):

    def __init__(self, root, transform=None, pre_transform=None, pre_filter=None):
        super().__init__(root, transform, pre_transform, pre_filter)

    @property
    def raw_file_names(self):
        return [f"event_{i}.csv" for i in range(1, 201)]

    @property
    def processed_file_names(self):
        return [f"event_{i}.pt" for i in range(1, 201)]
    
    @property
    def raw_dir(self):

        return os.path.join(self.root, "hits")
    
    @property
    def processed_dir(self):
        return os.path.join(self.root, "graphs")

    def download(self):
        # Download to `self.raw_dir`.
        pass

    def process(self):

        processes = []
        for i, raw_path in enumerate(self.raw_paths, start=1):
            out_file = os.path.join(self.processed_dir, f'event_{i}.pt')
            processes.append(multiprocessing.Process(target=raw_hits_to_data, args=(raw_path, out_file)))
            
        for p in processes:
            p.start()

        for p in processes:
            p.join()

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        data = torch.load(os.path.join(self.processed_dir, f'event_{idx + 1}.pt'), weights_only=False)
        return data



def generate_dataset(save_dir : str = "data") -> None:

    # track_number_lst = []
    # tdc_lst = []
    # ring_lst = []
    # pad_lst = []
    # plane_lst = []
    # hit_id_lst = []
    # event_id_lst = []

    def thread_helper(i):

        filepath = hitgraph_prefix + str(i) + hitgraph_suffix
        graph_dict = dict(np.load(filepath))

        num_hits = graph_dict["num_hits_per_graph"][0]

        track_number_lst = graph_dict["track_number"]
        tdc_lst = graph_dict["tdc"]
        ring_lst = graph_dict["ring"]
        pad_lst = graph_dict["pad"]
        plane_lst = graph_dict["plane"]

        hit_id_lst = np.arange(1, num_hits + 1).tolist()
        event_id_lst = [i] * num_hits

        df_dict = {
            "track_number" : track_number_lst,
            "tdc" : tdc_lst, 
            "ring" : ring_lst,
            "pad" : pad_lst,
            "plane" : plane_lst,
            "hit_id" : hit_id_lst,
            "evtid" : event_id_lst
        }

        df = pd.DataFrame(df_dict)

        # print("track numbers :", df['track_number'])
        # print("hit id list", df['hit_id'])

        hits_save_file = os.path.join(save_dir, "hits", f"event_{i}.csv")
        with open(hits_save_file, "w") as f:

            df.to_csv(f)

        in_graph = create_data_graph(df)

        df_copy = df.copy()
        df_copy.sort_values(by='hit_id')
        label_graph = create_truth_graph(df_copy)

        in_graph_data = from_networkx(in_graph, group_node_attrs=['tdc'])
        label_graph_data = from_networkx(label_graph)

        in_graph_data.label_index = label_graph_data.edge_index

        print("graph x shape: ", in_graph_data.x.shape)
        print("graph y shape: ", in_graph_data.y.shape)

        num_x_nodes = int(in_graph_data.x.shape[0])
        num_y_nodes = int(in_graph_data.y.shape[0])

        assert num_x_nodes == num_y_nodes

        in_graph_save_file = os.path.join(save_dir, "graphs", f"event_{i}.pt")
        
        torch.save(in_graph_data, in_graph_save_file)

        # label_graph_save_file = os.path.join(save_dir, "labels", f"event_{i}.pt")

        # torch.save(label_graph, label_graph_save_file)

    threads = []
    for idx in range(1, 201):

        threads.append(threading.Thread(target=thread_helper, args=[idx,]))

    for idx in range(1, 201):

        t = threads[idx]
        t.start()

    for idx in range(1, 201):

        t = threads[idx]
        t.join()
        



    #     track_number_lst.extend(graph_dict["track_number"])
    #     tdc_lst.extend(graph_dict["tdc"])
    #     ring_lst.extend(graph_dict["ring"])
    #     pad_lst.extend(graph_dict["pad"])
    #     plane_lst.extend(graph_dict["plane"])

    #     curr_hit_id_lst = np.arange(1, num_hits + 1).tolist()
    #     hit_id_lst.extend(curr_hit_id_lst)
    #     curr_event_id_lst = [i] * num_hits[0]
    #     event_id_lst.extend(curr_event_id_lst)


    #     # print("num hits: ", num_hits)
    #     if i == 1:
    #         print(len(track_number_lst))
    #         print(len(tdc_lst))
    #         print(len(ring_lst))
    #         print(len(pad_lst))
    #         print(len(plane_lst))
    #         print(len(event_id_lst))


    # df_dict = {
    #     "track_number" : track_number_lst,
    #     "tdc" : tdc_lst, 
    #     "ring" : ring_lst,
    #     "plane" : plane_lst,
    #     "hit_id" : hit_id_lst,
    #     "evtid" : event_id_lst
    # }


    # df = pd.DataFrame(df_dict)

    # if save_dir is not None:

    #     with open(save_dir, "w") as f:
    #         df.to_csv(f)

# if __name__ == "__main__":

    # generate_dataset("data")











