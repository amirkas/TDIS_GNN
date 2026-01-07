import logging
import random
from typing import Any, Optional

import pandas as pd
import numpy as np
import networkx as nx

from gnn_tracking.data_v2.config import DataConfig

EVENT_COLUMNS = ['track_number','momentum', 'theta', 'phi', 'z']
HIT_COLUMNS = ['track_number']
GROUP_BY_COLUMNS = ['evtid', 'track_number', 'plane', 'ring', 'pad']
INTEGER_COLUMNS = ['evtid','track_number','plane', 'ring', 'pad','hit_id']

logger = logging.getLogger(__name__)

def _read_event(config : DataConfig, skip_tracks : int = 0, num_tracks : Optional[int] = None):

    event_info = []
    hit_rows = []
    curr_track_num = 0
    track_i = 0
    i = 0

    with open(config.geant_file, 'r', encoding='utf-8') as f:

        for line in f:
            if line.startswith('Event'):
                curr_track_num = int(line.split()[1])
                track_i += 1
                if num_tracks and track_i > skip_tracks + num_tracks:
                    break
                if track_i > skip_tracks:
                    event_info.append([curr_track_num] + next(f).strip().split('\t'))
            elif track_i > skip_tracks:
                i += 1
                hit_rows.append([curr_track_num] + line.strip().split())

    
    event_df = pd.DataFrame(event_info, columns=EVENT_COLUMNS)
    event_df = event_df.apply(pd.to_numeric)

    event_df['pT'] = event_df['momentum'] * np.sin(np.deg2rad(event_df['theta']))

    hit_df = pd.DataFrame(hit_rows, columns = HIT_COLUMNS + config.columns)
    hit_df = hit_df.apply(pd.to_numeric)
    hit_df['track_number'] = hit_df['track_number'].astype(int)

    hit_df = hit_df[hit_df['ring'] != -999].reset_index(drop=True)

    return i, hit_df, event_df

def _deterministic_uniform_generator(config : DataConfig, seed : Any):

    random.seed(seed)
    return random.uniform(config.time_window_min, config.time_window_max)

def _select_first_hit_window(window):

    selected_rows = []
    current_window_start = window['tdc'].min()  # Start from the actual minimum hit time
    while current_window_start <= window['tdc'].max():
        # Filter the group to include only entries within the current 200 ns time window
        filtered_group = window[(window['tdc'] >= current_window_start) & (window['tdc'] < current_window_start + 200)]
        if not filtered_group.empty:
            selected_rows.append(filtered_group.iloc[0])
        # Move to the next 200 ns time window
        current_window_start += 200
    return pd.DataFrame(selected_rows)

def process_events(config : DataConfig, skip_tracks : int = 0, num_tracks : Optional[int] = None):

    _, hit_df, _ = _read_event(config, skip_tracks=skip_tracks, num_tracks=num_tracks)
    initial_num_lines = len(hit_df)
    logger.info(f"Read in {initial_num_lines} lines")

    hit_df = hit_df[hit_df['ring'] != -999].copy()

    min_track_num = hit_df['track_number'].min()
    hit_df['evtid'] = 1 + (hit_df['track_number'] - min_track_num + skip_tracks) // config.multiplicity
    
    if config.ksmear is None:

        hit_df = hit_df.groupby(
            GROUP_BY_COLUMNS,
            as_index=False
        ).agg({'raw_tdc' : 'mean'})
        hit_df['tdc'] = hit_df['raw_tdc']

    elif config.ksmear == 1:

        transform_fn = lambda x : x - x.min() + _deterministic_uniform_generator(config, x.name)

        tmp_df = hit_df.groupby('track_number')

        hit_df['tdc'] = tmp_df['raw_tdc'].transform(transform_fn)

        cond = (hit_df['tdc'] > config.hit_time_cut_min) & (hit_df['tdc'] < config.hit_time_cut_max)
        hit_df = hit_df[cond]

        cols_to_group = GROUP_BY_COLUMNS[:].remove('track_number')

        hit_df = hit_df.groupby(['evtid', 'plane', 'ring', 'pad'], group_keys=False).apply(_select_first_hit_window)

    else:
        hit_df['tdc'] = hit_df['raw_tdc']

    logger.info(f"Kept {len(hit_df)} out of {initial_num_lines} lines.")

    sort_cols = GROUP_BY_COLUMNS + ['tdc']
    hit_df.sort_values(by=sort_cols, inplace=True)
    
    hit_df['hit_id'] = hit_df.groupby('evtid').cumcount()

    hit_df[INTEGER_COLUMNS] = hit_df[INTEGER_COLUMNS].astype('int64')

    return hit_df.reset_index(drop=True)



def build_hit_graph(hits : pd.DataFrame, config : DataConfig, event_id: int) -> nx.DiGraph:

    G = nx.DiGraph()

    track_numbers = hits['track_number'].unique()

    for track_num in track_numbers:

        track_hits = hits[hits['track_number'] == track_num]

        track_hits.sort_values(by='hit_id', inplace=True)

        hit_id_lst = list(track_hits['hit_id'])


        # Add node along with node features to the graph
        for hit_id in hit_id_lst:
            row = track_hits.loc[track_hits['hit_id'] == hit_id].iloc[0]
            attribute_series = row.drop(columns=['hit_id', 'adc', 'zdrift', 'evtid', 'raw_tdc'])
            attributes = dict(attribute_series.to_dict())
            for k in ['hit_id', 'adc', 'zdrift', 'evtid', 'raw_tdc']:
                del attributes[k]
            G.add_node(hit_id, **attributes)

        # Connect nodes via directed edges from source hit to destination hit
        src, dst = hit_id_lst[:-1], hit_id_lst[1:]

        for src_hit_id, dst_hit_id in zip(src, dst):

            G.add_edge(src_hit_id, dst_hit_id, true_edge=1.0)

    return G

    
            
            
            












    