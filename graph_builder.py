import re
import json
import math
from typing import Any, Optional, Dict

import pandas as pd
import numpy as np

from torch_geometric.data import HeteroData

from gnn_lib.graph.base import BaseDirectedGraphBuilder

FEATURE_COLS = ['tdc']
POSITION_COLS = ['ring', 'pad', 'plane']

def load_geometry(file_path = "/global/cfs/cdirs/m3763/shujie/tdis/data/scripts/geometry.txt"):
    # Load the file and preprocess the content to make it valid JSON
    with open(file_path, "r") as file:
        content = file.read()
    # Fix the single quotes and property name issues
    content_fixed = re.sub(r"'", '"', content)  # Replace single quotes with double quotes
    content_fixed = re.sub(r"(?<=\w):", r'":', content_fixed)  # Add quotes around property names
    content_fixed = re.sub(r"(?<=\{)(\w+):", r'"\1":', content_fixed)  # Handle keys at the start of objects
    # Parse the JSON content
    data = json.loads(content_fixed)
    # Preprocess data for fast lookups
    lookup = {}
    for planepair in data["planepairs"]:
        for plane in planepair["planes"]:
            for ring in plane["rings"]:
                lookup[(plane["id"], ring["id"])] = {
                    "z": plane["z"],
                    "r": ring["r"],
                    "phi0": ring["phi0"],
                }
    return lookup

## input: arrays of plane, ring, and pad ids along with lookup=load_geometry()
## plane id: 0 - 9
## ring id: 0 - 20
## pad id: 0 - 121
## will extract z, r, phi0 from the lookup table, then compute corresponding phi, x, y for the pad center
def get_geometries(plane_ids, ring_ids,pad_ids, lookup) -> pd.DataFrame:
    if len(plane_ids) != len(ring_ids):
        raise ValueError("plane_ids and ring_ids must have the same length.")
    lz = []
    lr = []
    # lphi0 = []
    lx = []
    ly = []
    lphi = []
    dphi = 2*np.pi/122.0

    for plane_id, ring_id, pad_id in zip(plane_ids, ring_ids, pad_ids):
        result = lookup.get((plane_id, ring_id))
        if result:
            lz.append(result['z'])
            lr.append(result['r'])
            # lphi0.append(result['phi0'])
            phi_digi  = result['phi0']+pad_id*dphi + dphi
            x_digi    = result['r']*np.cos(phi_digi)/100 #-0.5*dphi)
            y_digi    = result['r']*np.sin(phi_digi)/100 #-0.5*dphi)
            lx.append(x_digi)
            ly.append(y_digi)
            lphi.append(phi_digi)
        else:
            lz.append(-1)
            lr.append(-1)
            # lphi0.append(-1)
            lx.append(-1)
            ly.append(-1)
            lphi.append(-1)
            print(f"ERROR(get_geometries): plane {plane_id}, ring {ring_id} does not exist.")

    return pd.DataFrame({
                "z": np.array(lz)*100, # convert to cm
                "r": np.array(lr)*100,
                "x": np.array(lx)*100,
                "y": np.array(ly)*100,
                "phi": np.array(lphi),
                # "phi0": np.array(lphi0)
    })

class TdisGraphBuilder(BaseDirectedGraphBuilder):

    def edge_condition(self, src_node: Any, src_node_attr: Any, dst_node: Any, dst_node_attr: Any) -> bool:
        
        src_ring = src_node_attr['pos_ring']
        src_pad = src_node_attr['pos_pad']
        src_plane = src_node_attr['pos_plane']

        dst_ring = dst_node_attr['pos_ring']
        dst_pad = dst_node_attr['pos_pad']
        dst_plane = dst_node_attr['pos_plane']

        ring_diff = dst_ring - src_ring
        pad_diff = abs(dst_pad  - src_pad) % 121
        plane_diff = dst_plane - src_plane

        return (0 <= ring_diff <= 1) and (-1 <= pad_diff <= 1) and (-1 <= plane_diff <= 1)
    
    def edge_attribute(self, src_node: Any, src_node_attr: Any, dst_node: Any, dst_node_attr: Any) -> Dict[str, Any]:
        
        src_tdc = src_node_attr['tdc']
        src_ring = src_node_attr['pos_ring']
        src_r = src_node_attr['pos_r']
        src_pad = dst_node_attr['pos_pad']
        src_plane = src_node_attr['pos_plane']

        dst_tdc = dst_node_attr['tdc']
        dst_ring = dst_node_attr['pos_ring']
        dst_r = dst_node_attr['pos_r']
        dst_pad = dst_node_attr['pos_pad']
        dst_plane = dst_node_attr['pos_plane']

        delta_tdc = dst_tdc - src_tdc
        delta_plane = dst_plane - src_plane
        dist = math.sqrt((dst_ring - src_ring) ** 2 + (dst_plane - src_plane) ** 2 )
        direction = (dst_pad  - src_pad) % 121

        return {"delta_tdc" : delta_tdc * delta_plane, "dist" : dist, "direction" : direction}
    
class TdisTruthGraphBuilder(BaseDirectedGraphBuilder):

    def edge_condition(self, src_node: Any, src_node_attr: Any, dst_node: Any, dst_node_attr: Any) -> bool:
        
        src_track_n = src_node_attr['track_number']
        src_hit_id = src_node_attr['hit_id']

        dst_track_n = dst_node_attr['track_number']
        dst_hit_id = dst_node_attr['hit_id']

        # print(src_track_n, src_hit_id, dst_track_n, dst_hit_id)

        return (src_track_n == dst_track_n) and ((dst_hit_id - src_hit_id) == 1)


def create_data_graph(
        event_hits : pd.DataFrame,
        tdc_cut : Optional[float] = None,
        geometry_file : str = "/global/cfs/cdirs/m3763/shujie/tdis/data/scripts/geometry.txt"
        ) -> TdisGraphBuilder:

    event_hits = event_hits.copy()

    # event_hits.drop(columns=[
    #     'track_number',
    #     'evtid',
    #     'hit_id'
    #     ],
    #     inplace=True
    # )

    if tdc_cut:

        mask = event_hits['tdc'] >= tdc_cut
        event_hits = event_hits.iloc[mask]        

    plane_ids = event_hits['plane']
    ring_ids = event_hits['ring']
    pad_ids = event_hits['pad']

    geo_lookup = load_geometry(file_path=geometry_file)
    geo = get_geometries(plane_ids, ring_ids, pad_ids, geo_lookup)

    G = TdisGraphBuilder()

    idx = 0
    for i, row in event_hits.iterrows():

        row_dict = row.to_dict()
        track_num = row_dict['track_number']
        tdc = row_dict['tdc']
        ring, pad, plane = row_dict['ring'], row_dict['pad'], row_dict['plane']
        x, y, z = geo.x.loc[i], geo.y.loc[i], geo.z.loc[i]
        r, phi = geo.r.loc[i], geo.phi.loc[i]
        pos_coords = [ring, pad, plane]
        pos_euclidian = [x, y, z]
        pos_cylindrical = [r, phi, z]
        
        feature_dict = {}
        feature_dict['track_number'] = track_num
        feature_dict['tdc'] = tdc
        feature_dict['ring'] = ring
        feature_dict['pad'] = pad 
        feature_dict['plane'] = plane
        feature_dict['pos_ring'] = ring #Include duplicate to access attribute in PyG data object
        feature_dict['pos_pad'] = pad #Include duplicate to access attribute in PyG data object
        feature_dict['pos_plane'] = plane #Include duplicate to access attribute in PyG data object
        feature_dict['pos_x'] = x
        feature_dict['pos_y'] = y
        feature_dict['pos_z'] = z
        feature_dict['pos_r'] = r
        feature_dict['pos_phi'] = phi
        feature_dict['pos_coords'] = pos_coords
        feature_dict['pos_euclidian'] = pos_euclidian
        feature_dict['pos_cylindrical'] = pos_cylindrical

        G.add_node(idx, **feature_dict)
        idx += 1

    G.add_all_edges(allow_self_edges=False)

    print("Num train edges: ", G.number_of_edges())

    return G


def create_truth_graph(event_hits : pd.DataFrame) -> TdisTruthGraphBuilder:
    
    event_hits = event_hits.copy()

    all_feature_cols = FEATURE_COLS + POSITION_COLS 

    event_hits.drop(columns=all_feature_cols, inplace=True)

    G = TdisTruthGraphBuilder()

    idx = 0
    for i, row in event_hits.iterrows():

        feature_dict = row.to_dict()
        G.add_node(idx, **feature_dict)
        idx += 1

    G.add_all_edges(allow_self_edges=False)

    print("Num true edges: ", G.number_of_edges())

    return G

