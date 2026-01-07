import copy
import math
from typing import Optional, Union, Sequence, Literal, TypeAlias, Type, Dict
from sklearn.utils import class_weight

import torch
import torch.nn.functional as F
import lightning as L

from gnn_tracking.encoding.edge_decoder import SimpleEdgeDecoder, TrackDecoder, NormalizedGumbelEdgeDecoder

from gnn_tracking.lightning.logger import Metrics

HiddenDim : TypeAlias = Optional[Union[int, torch.Tensor, Sequence[int]]]
OutputType : TypeAlias = Literal['logits', 'probs']

class AnnealTemperature(L.Callback):
     
    def on_validation_epoch_end(self, trainer, pl_module):

        if hasattr(pl_module, 'anneal_end_epoch') and pl_module.anneal_end_epoch is not None and pl_module.current_epoch >= pl_module.anneal_end_epoch:
            return 
        
        if pl_module.current_epoch % pl_module.epochs_for_tau_update == 0:
            updated_tau = pl_module.tau * pl_module.tau_factor
            pl_module.tau = updated_tau


class TDISTrackModule(L.LightningModule):

    def __init__(
            self,
            net : torch.nn.Module,
            lr=1e-3, 
            betas=(0.9, 0.99),
            weight_decay=1e-5,
            amsgrad : bool = False,
            freeze_model : bool = False,
            edge_decoder : Literal['simple', 'gumbel', 'track'] = 'simple',
            edge_decoder_init_args : Dict = {},
            edge_decoder_args : Dict = {},
            start_tau : float = 4.0,
            end_tau : Optional[float] = 0.5,
            tau_factor : Optional[float]= None,
            epochs_for_tau_update : int = 1,
            temperature_anneal_final_epoch : Optional[int] = None,
            pos_weight : float = 1.0,
            log_metrics : Metrics = Metrics()
            ):
        
        super().__init__()
        
        self.net = net.cuda()
        self.lr = lr
        self.betas = betas
        self.weight_decay = weight_decay
        self.amsgrad = amsgrad
        self.freeze_model = freeze_model

        if self.freeze_model:
            for _, param in self.net.named_parameters():
                param.requires_grad = False
        self.edge_decoder_type : Literal['simple', 'gumbel', 'track'] = edge_decoder
        self.edge_decoder_init_args = edge_decoder_init_args
        self.edge_decoder_args = edge_decoder_args
        try:
            match edge_decoder:
                case 'simple':
                    self._edge_decoder = SimpleEdgeDecoder(**edge_decoder_init_args)
                case 'gumbel':
                    self._edge_decoder = NormalizedGumbelEdgeDecoder(**edge_decoder_init_args)
                case 'track':
                    self._edge_decoder = TrackDecoder(**edge_decoder_init_args)
                case _:
                    raise ValueError(f"{edge_decoder} is not a valid edge decoder")
        except Exception as e:
            raise ValueError(f"Could not initialize edge decoder. Error {e}")
            
        self.start_tau = start_tau
        self.tau = self.start_tau
        self.tau_factor = tau_factor
        self.end_tau = end_tau
        self.anneal_end_epoch = temperature_anneal_final_epoch
        self.epochs_for_tau_update = epochs_for_tau_update
        
        self.pos_weight = torch.Tensor([pos_weight]).cuda()

        self.log_metrics = log_metrics

        self.train_metrics = log_metrics.metric_collection(prefix='train')
        self.train_output_metrics = log_metrics.output_metric_collection(prefix='train')
        self.valid_metrics = self.train_metrics.clone(prefix='valid ')
            
        self.save_hyperparameters(ignore='log_metrics')

    def setup(self, stage : str):

        if self.end_tau is not None:
            total_tau_factor = self.end_tau / self.start_tau
            if self.anneal_end_epoch is not None:
                num_update_epochs = self.anneal_end_epoch // self.epochs_for_tau_update
                assert isinstance(num_update_epochs, int)
            else:
                num_update_epochs = self.trainer.max_epochs // self.epochs_for_tau_update
                assert isinstance(num_update_epochs, int)
            self.tau_factor = math.pow(total_tau_factor, (1 / num_update_epochs))
    
    def forward(self, data, output_type : OutputType = 'probs', hard : bool = False):

        x = data.dummy_x.float().cuda()
        x.requires_grad_()
        num_nodes = data.x.size(dim=0)
        
        edge_index = data.edge_index.cuda()
        dummy_edge_index = data.dummy_edge_index.cuda()
        
        fake_edge_index = data.fake_edge_index.cuda()
        
        z = self.net(x, fake_edge_index)

        if self.edge_decoder_type == 'gumbel':
            out = self._edge_decoder(z, edge_index, dummy_edge_index, tau=self.tau, hard=hard, max_num_nodes=num_nodes, **self.edge_decoder_args)
        else:
            out = self._edge_decoder(z, edge_index, temperature=self.tau, output_type=output_type, hard=hard, **self.edge_decoder_args)
        
        return out

    def training_step(self, batch, batch_idx):
         
        edge_labels = batch.true_edge.cuda()
        # print("Number of candidate edges: ", batch.edge_index.size(dim=1))
        # print("Number of true edges: ", batch.truth_edge_index.size(dim=1))
        out = self(batch, output_type='logits', hard=False).cuda()

        if isinstance(self._edge_decoder, NormalizedGumbelEdgeDecoder):
            loss = F.kl_div(torch.log(out), edge_labels)
        else:
            loss = F.binary_cross_entropy_with_logits(out, edge_labels, pos_weight=self.pos_weight)

        
        self.log("train loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=1)
        self.log("lr", self.trainer.lr_scheduler_configs[0].scheduler.optimizer.param_groups[0]["lr"], on_epoch=True, on_step=False, logger=True)
        self.log("temperature", self.tau, on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=1)

        with torch.no_grad():
            output_metrics = self.train_output_metrics(out)
            self.log_dict(output_metrics, on_step=True, on_epoch=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        
        edge_labels = batch.true_edge.cuda()
        out = self(batch, output_type='logits', hard=False)
        out_with_probs = self(batch, output_type='probs', hard=False)

        if isinstance(self._edge_decoder, NormalizedGumbelEdgeDecoder):
            loss = F.kl_div(torch.log(out), edge_labels)
        else:
            loss = F.binary_cross_entropy_with_logits(out, edge_labels, pos_weight=self.pos_weight)

        with torch.no_grad():
            self.log("validation loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=1)
            self.valid_metrics.update(out_with_probs, edge_labels)


    def log_model_gradient_norms(self):

        # Do not log gradient norms if specified
        if not self.log_metrics.log_model_gradient_norms:
            return

        with torch.no_grad():
            for name, param in self.net.named_parameters():
                if param.grad is not None:

                    name = str(name)
                    name_lst = name.split('.')
                    updated_name = "/".join(name_lst)
                    tag = f"gradient_norm_model/{updated_name}"
                    grad_norm = param.grad.norm().item()

                    self.log(tag, grad_norm, on_step=False, on_epoch=True, logger=True)

    def log_edge_decoder_gradient_norms(self):

        # Do not log gradient norms if specified
        if not self.log_metrics.log_edge_decoder_gradient_norms:
            return
        
        with torch.no_grad():
        
            for name, param in self._edge_decoder.named_parameters():
                if param.grad is not None:

                    name = str(name)
                    name_lst = name.split('.')
                    updated_name = "/".join(name_lst)
                    tag = f"gradient_norm_edge_decoder/{updated_name}"
                    grad_norm = param.grad.norm().item()

                    self.log(tag, grad_norm, on_step=False, on_epoch=True, logger=True)
        


    def on_train_epoch_end(self) -> None:
        with torch.no_grad():
            self.log_model_gradient_norms()
            self.log_edge_decoder_gradient_norms()
            self.train_metrics.reset()

    def on_validation_epoch_end(self) -> None:
        with torch.no_grad():
            self.log_dict(self.valid_metrics.compute())
            self.valid_metrics.reset()
        
    def predict_step(self, batch):
        out_labels = self(batch, 'probs', hard=True)
        data = copy.deepcopy(batch)
        data.predictions = out_labels
        return data

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, betas=self.betas, weight_decay=self.weight_decay, amsgrad=self.amsgrad)
        last_epoch = self.anneal_end_epoch if self.anneal_end_epoch is not None else -1
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=self.tau_factor, total_iters=last_epoch)
        return {
            "optimizer" : optimizer, 
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "name": "ConstantLR_scheduler",
            },
        }


            



