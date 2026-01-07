import typing
import copy
from typing import Optional, Union, Sequence, Literal, TypeAlias

import torch
import torch.nn.functional as F
import lightning as L
from torchmetrics.classification import (
    BinaryPrecision,
    BinaryAccuracy,
    BinaryJaccardIndex,
    BinaryAUROC,
    AveragePrecision,
    F1Score,
    Recall
)


from gnn.gnn_tracking.models.old.tdis_grnn import TdisGRNN
from gnn_tracking.encoding.edge_decoder import SimpleEdgeDecoder, TrackDecoder

HiddenDim : TypeAlias = Optional[Union[int, torch.Tensor, Sequence[int]]]
OutputType : TypeAlias = Literal['logits', 'probs']


class AnnealTemperature(L.Callback):
     
    def on_validation_epoch_end(self, trainer, pl_module):

        updated_tau = pl_module.tau * pl_module.tau_factor
        pl_module.tau = updated_tau

class TDISModule(L.LightningModule):

    def __init__(
            self,
            model : torch.nn.Module,
            edge_decoder : Literal['simple', 'track'],
            lr=1e-3, betas=(0.55, 0.65),
            start_tau=4,
            tau_factor=0.98,
            pos_weight : float = 1.0,
            segment_to_tracks : bool = True
            ):
        
        super().__init__()
         
        self.model = model.cuda()
        if edge_decoder == 'simple':
            self.edge_decoder = SimpleEdgeDecoder().cuda()
        elif edge_decoder == 'track':
            self.edge_decoder = TrackDecoder().cuda()
        self.lr = lr
        self.betas = betas
        self.start_tau = start_tau
        self.tau = self.start_tau
        self.tau_factor = tau_factor
        self.pos_weight = torch.Tensor([pos_weight]).cuda()
        self.segment_to_tracks = segment_to_tracks

        self.save_hyperparameters(ignore=['model'])

        self.precision = BinaryPrecision()
        self.accuracy = BinaryAccuracy()
        self.f1_score = F1Score(task='binary')
        self.recall = Recall(task='binary')
        self.jacard_index = BinaryJaccardIndex()
        self.auroc = BinaryAUROC(validate_args=False)
        self.avg_precision = AveragePrecision(task='binary', thresholds=None, validate_args=False, normalization=None, )
    
    def forward(self, data, output_type : OutputType = 'probs', as_one_hot : bool = False):

        initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

        x = data.x.float().cuda()
        x.requires_grad_()
        
        edge_index = data.edge_index.cuda()
        position = data.pos_euclidian.float().cuda()
        edge_attr = data.edge_attr.cuda()
        edge_attr.requires_grad_()

        z = self.model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
        if isinstance(self.edge_decoder, TrackDecoder):
            out = self.edge_decoder(z, edge_index, temperature=self.tau, output_type=output_type, as_one_hot=as_one_hot, segment_to_tracks=self.segment_to_tracks)
        else:
            sigmoid = output_type == 'probs'
            out = self.edge_decoder(z, edge_index, sigmoid=sigmoid)
        return out

    def training_step(self, batch, batch_dix):
         
        edge_labels = batch.edge_labels.cuda()
        out = self(batch, output_type='logits', as_one_hot=False).cuda()
        loss = F.binary_cross_entropy_with_logits(out, edge_labels, pos_weight=self.pos_weight)

        self.log("train loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=5)
        self.log("Temperature", self.tau, on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=5)

        return loss
    
    def validation_step(self, batch, batch_idx):
        
        edge_labels = batch.edge_labels.cuda()
        out = self(batch, output_type='logits', as_one_hot=False)
        out_with_probs = self(batch, output_type='probs', as_one_hot=False)

        loss = F.binary_cross_entropy_with_logits(out, edge_labels, pos_weight=self.pos_weight)

        self.accuracy(out_with_probs, edge_labels)
        self.precision(out_with_probs, edge_labels)
        self.recall(out_with_probs, edge_labels)
        self.f1_score(out_with_probs, edge_labels)
        self.jacard_index(out_with_probs, edge_labels)
        self.auroc.update(out_with_probs, edge_labels)
        self.avg_precision(out_with_probs, edge_labels)

        self.log("validation loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=5)
        self.log("validation accuracy", self.accuracy, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation precision", self.precision, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation recall", self.recall, on_step=False, on_epoch=True, prog_bar=True)
        self.log("validation f1_score", self.f1_score, on_step=False, on_epoch=True, prog_bar=True)
        self.log("validation jaccard index", self.jacard_index, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation average precision (AUPRC)", self.avg_precision, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation AUROC", self.auroc, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)

    def predict_step(self, batch):
        out_labels = self(batch, 'probs', as_one_hot=True)
        data = copy.deepcopy(batch)
        data.predictions = out_labels
        return data

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, betas=self.betas, weight_decay=1e-5)
        return optimizer
        
class TdisGRNNTrainer(L.LightningModule):


    def __init__(
            self,
            out_state_dim : int,
            hidden_dims : HiddenDim,
            lr=1e-3, betas=(0.55, 0.65),
            start_tau=4,
            tau_factor=0.98,
            pos_weight : float = 1.0,
            segment_to_tracks : bool = True
            ):
        
        super().__init__()
         
        self.model = TdisGRNN(
            in_state_dim=3,
            out_state_dim=out_state_dim,
            equivariant_edge_dim=3,
            num_subgraphs=21,
            num_iters=1,
            hidden_state_mlp_dims=hidden_dims,
            attention_heads=1,
            add_self_loops=True,
            dropout=0.05,
            bias=False,
            residual=True
        ).cuda()

        self.lr = lr
        self.betas = betas
        self.start_tau = start_tau
        self.tau = self.start_tau
        self.tau_factor = tau_factor
        self.pos_weight = torch.Tensor([pos_weight]).cuda()
        self.segment_to_tracks = segment_to_tracks

        self.save_hyperparameters()

        # self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)

        self.precision = BinaryPrecision()
        self.accuracy = BinaryAccuracy()
        self.f1_score = F1Score(task='binary')
        self.recall = Recall(task='binary')
        self.jacard_index = BinaryJaccardIndex()
        self.auroc = BinaryAUROC(validate_args=False)
        self.avg_precision = AveragePrecision(task='binary', thresholds=None, validate_args=False, normalization=None, )
    
    def forward(self, data, output_type : OutputType = 'probs', as_one_hot : bool = False):

        initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

        x = data.x.float().cuda()
        x.requires_grad_()
        
        edge_index = data.edge_index.cuda()
        position = data.pos_euclidian.float().cuda()
        edge_attr = data.edge_attr.cuda()
        edge_attr.requires_grad_()

        z = self.model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
        out = self.model.decoder(z, edge_index, temperature=self.tau, output_type=output_type, as_one_hot=as_one_hot, segment_to_tracks=self.segment_to_tracks)
        return out


    def training_step(self, batch, batch_dix):
         
        edge_labels = batch.edge_labels.cuda()
        out = self(batch, output_type='logits', as_one_hot=False).cuda()
        loss = F.binary_cross_entropy_with_logits(out, edge_labels, pos_weight=self.pos_weight)

        self.log("train loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=5)
        self.log("Temperature", self.tau, on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=5)

        return loss
    
    def validation_step(self, batch, batch_idx):
        
        edge_labels = batch.edge_labels.cuda()
        out = self(batch, output_type='logits', as_one_hot=False)
        out_with_probs = self(batch, output_type='probs', as_one_hot=False)

        loss = F.binary_cross_entropy_with_logits(out, edge_labels, pos_weight=self.pos_weight)

        self.accuracy(out_with_probs, edge_labels)
        self.precision(out_with_probs, edge_labels)
        self.recall(out_with_probs, edge_labels)
        self.f1_score(out_with_probs, edge_labels)
        self.jacard_index(out_with_probs, edge_labels)
        self.auroc.update(out_with_probs, edge_labels)
        self.avg_precision(out_with_probs, edge_labels)

        self.log("validation loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=5)
        self.log("validation accuracy", self.accuracy, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation precision", self.precision, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation recall", self.recall, on_step=False, on_epoch=True, prog_bar=True)
        self.log("validation f1_score", self.f1_score, on_step=False, on_epoch=True, prog_bar=True)
        self.log("validation jaccard index", self.jacard_index, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation average precision (AUPRC)", self.avg_precision, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)
        self.log("validation AUROC", self.auroc, on_step=False, on_epoch=True, prog_bar=True, batch_size=5)

    def predict_step(self, batch):
        out_labels = self(batch, 'probs', as_one_hot=True)
        data = copy.deepcopy(batch)
        data.predictions = out_labels
        return data

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, betas=self.betas, weight_decay=1e-5)
        return optimizer
    

         

         

