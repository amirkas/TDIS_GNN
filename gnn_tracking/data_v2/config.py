from typing import Optional, NamedTuple, Union

Number = Union[int, float]

class DataConfig(NamedTuple):

    geant_file : str
    geometry_file : str = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/gnn_tracking/data_v2/resources/geometry.txt"
    ksmear : Optional[int] = 1
    multiplicity : int = 500
    columns = ['raw_tdc', 'adc', 'ring', 'pad', 'plane', 'zdrift']

    time_window_min : Number = -1300
    time_window_max : Number = 1300
    hit_time_cut_min : Number = -250
    hit_time_cut_max : Number = 1250

    skip_ring : int = 0
    skip_pad : int = 0
    skip_plane : int = 0