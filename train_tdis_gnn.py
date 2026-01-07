
import torch
from lightning.pytorch import Trainer
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose


from gnn.old.lightning.module import TDISModule, AnnealTemperature
from gnn.gnn_tracking.models.old.tdis_grnn import TdisGRNN
from gnn_tracking.models.edge_network import EdgeNetwork
from gnn_tracking.data.dataset import TdisDataset
from gnn_tracking.transform.edges import AddKHopFakeEdges, AddTdisEdgeFeatures




torch.set_float32_matmul_precision("high")

NUM_RINGS = 21
NUM_ITERS = 7
OUT_DIM = 256
NUM_EPOCHS = 300
BATCH_SIZE = 1
BATCH_KEYS = ['x', 'pos', 'edge_index', 'fake_edge_index', 'edge_label_index']

delta = 0 if NUM_RINGS % NUM_ITERS else 1
k = NUM_RINGS // NUM_ITERS + delta


composed_transform = Compose([AddKHopFakeEdges(k), AddTdisEdgeFeatures(use_fake_edge_index=True)])

dataset = TdisDataset(root="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/data", transform=composed_transform)
shuffled_dataset = dataset.shuffle(return_perm=False)

assert isinstance(shuffled_dataset, Dataset)
train_dataset = shuffled_dataset.index_select(slice(None, 160, None))
valid_dataset = shuffled_dataset.index_select(slice(160, None, None))

train_loader = DataLoader(dataset=train_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS, num_workers=64)
validation_loader = DataLoader(dataset=valid_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS, num_workers=64)

# net = TdisGRNN(
#     in_state_dim=3,
#     out_state_dim=128,
#     equivariant_edge_dim=3,
#     num_subgraphs=21,
#     num_iters=1,
#     hidden_state_mlp_dims=[32, 64, 64, 128],
#     attention_heads=1,
#     add_self_loops=True,
#     dropout=0.05,
#     bias=False,
#     residual=True
# ).cuda()

# net = EdgeNetwork(
#     in_state_dim=3,
#     out_state_dim=OUT_DIM,
#     equivariant_edge_dim=3,
#     num_iters=NUM_ITERS,
#     hidden_state_mlp_dims=[128, 128, 128],
#     # node_encoder_hidden_activation=None,
#     node_encoder_output_activation='tanh',
#     attention_heads=5,
#     dropout=0.05,
#     bias=False,
#     residual=True
# )

net = EdgeNetwork(
    in_state_dim=3,
    out_state_dim=OUT_DIM,
    equivariant_edge_dim=3,
    num_iters=NUM_ITERS,
    hidden_state_mlp_dims=[16, 16, 16],
    # node_encoder_hidden_activation=None,
    node_encoder_output_activation='tanh',
    attention_heads=5,
    dropout=0.05,
    bias=False,
    residual=True
)

# model = TDISModule(model=net, edge_decoder='simple', lr=1e-3, start_tau=4, tau_factor=0.975, pos_weight=3, segment_to_tracks=False)
model = TDISModule(
    model=net,
    model_out_dim=OUT_DIM,
    edge_decoder='simple',
    lr=1e-4,
    betas=(0.55, 0.65),
    weight_decay=1e-1,
    start_tau=1,
    tau_factor=0.995,
    pos_weight=3,
    segment_to_tracks=True,
)
temp_callback = AnnealTemperature

trainer = Trainer(
    devices=1,
    accelerator="gpu",
    max_epochs=NUM_EPOCHS,
    enable_progress_bar=True,
    enable_model_summary=True,
    log_every_n_steps=10  
)

if __name__ == "__main__":  

    trainer.fit(model, train_loader, validation_loader)
