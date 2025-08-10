
import os
from pathlib import Path

import torch
from lightning.pytorch import Trainer
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader

from gnn_tracking.models.tdis_grnn_trainer import TdisGRNNTrainer, AnnealTemperature
from prepare_dataset import TdisDataset
from analysis import OutputGraphs

torch.set_float32_matmul_precision("high")

NUM_EPOCHS = 100
BATCH_SIZE = 1
BATCH_KEYS = ['x', 'pos', 'edge_index', 'edge_label_index']

dataset = TdisDataset(root="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/data")
dataset = dataset.shuffle(return_perm=False)

assert isinstance(dataset, Dataset)
train_dataset = dataset.index_select(slice(None, 160, None))
valid_dataset = dataset.index_select(slice(160, None, None))

train_loader = DataLoader(dataset=train_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS, num_workers=64)
validation_loader = DataLoader(dataset=valid_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS, num_workers=64)

checkpoint = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/lightning_logs/version_11/checkpoints/epoch=99-step=16000.ckpt"
PREDICTION_DIR = "predictions"

if not os.path.exists(PREDICTION_DIR):

    os.mkdir(PREDICTION_DIR)

trainer = Trainer(
    devices=1,
    accelerator="gpu",
    max_epochs=NUM_EPOCHS,
    enable_progress_bar=True,
    enable_model_summary=True,
    callbacks=AnnealTemperature(),
    log_every_n_steps=10
    
)

model = TdisGRNNTrainer.load_from_checkpoint(checkpoint)

data_list = trainer.predict(model, validation_loader)


for i, data in enumerate(data_list):

    assert isinstance(data, Data)
    output_graphs = OutputGraphs(data)
    pred_dir = os.path.join(PREDICTION_DIR, f"sample_{i}")

    if not os.path.exists(pred_dir):
        os.mkdir(pred_dir)

    # for plane in range(0, 10):

        # all_graph_file = os.path.join(pred_dir, f"full_graph_plane_{plane}.pdf")
        # pred_graph_file = os.path.join(pred_dir, f"pred_graph_plane_{plane}.pdf")
        # heatmap_graph_file = os.path.join(pred_dir, f"heatmap_graph_plane_{plane}.pdf")
    purity_file = str(Path(os.path.join(pred_dir, f"purity.pdf")))
    eff_file = str(Path(os.path.join(pred_dir, f"efficiency.pdf")))


    output_graphs.get_purity_and_eff(purity_savefile=purity_file, eff_savefile=eff_file)

        

    

    
    
        


        # output_graphs.plane_fig(plane, savefile=all_graph_file)
        # output_graphs.plane_predicted_graph(plane, savefile=pred_graph_file)
        # output_graphs.plane_heatmap(plane, savefile=heatmap_graph_file)
        # output_graphs.get_purity_and_eff(savefile=eff_purity_graph_file)



    




