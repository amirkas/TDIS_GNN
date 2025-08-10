from typing import Optional, Union
from pathlib import Path



import torch
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary


PathType = Union[Path, str]

GRADIENT_NORM_TAG = "Gradients"

def log_gradient_norms(writer : SummaryWriter, model : torch.nn.Module, global_step : int, log_every_n_steps : int = 1):

    if global_step & log_every_n_steps != 0:
        return

    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.grad is not None:

                name = str(name)
                name_lst = name.split('.')
                updated_name = "/".join(name_lst)
                tag = f"{GRADIENT_NORM_TAG}/{updated_name}"
                grad_norm = param.grad.norm().item()

                writer.add_scalar(tag, grad_norm, global_step, new_style=True)


    
def log_model_config(model : torch.nn.Module, optimizer : Optional[torch.optim.Optimizer] = None, logdir : PathType = 'runs'):


    pass
