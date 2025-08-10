
import torch
from lightning.pytorch import Trainer
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader

from gnn_tracking.models.tdis_grnn_trainer import TdisGRNNTrainer, AnnealTemperature
from prepare_dataset import TdisDataset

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


model = TdisGRNNTrainer(128, [32, 64, 64, 128], lr=1e-3, start_tau=4, tau_factor=0.975, pos_weight=3, segment_to_tracks=False)
temp_callback = AnnealTemperature


trainer = Trainer(
    devices=1,
    accelerator="gpu",
    max_epochs=NUM_EPOCHS,
    enable_progress_bar=True,
    enable_model_summary=True,
    callbacks=AnnealTemperature(),
    log_every_n_steps=10
    
)

trainer.fit(model, train_loader, validation_loader)
