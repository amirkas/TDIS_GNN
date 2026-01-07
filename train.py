import torch

from lightning import Trainer, LightningModule
from lightning.pytorch.loggers import Logger
from lightning.pytorch.cli import SaveConfigCallback, LightningCLI

from gnn_tracking.lightning.module_v2 import TDISTrackModule
from gnn_tracking.lightning.data_module import TdisDataModule

class LoggerSaveConfigCallback(SaveConfigCallback):
    def save_config(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if isinstance(trainer.logger, Logger):
            config = self.parser.dump(self.config, skip_none=False)  # Required for proper reproducibility
            trainer.logger.log_hyperparams({"config": config})

def cli_main():

    cli = LightningCLI(TDISTrackModule, TdisDataModule, save_config_callback=LoggerSaveConfigCallback)

if __name__ == "__main__":

    torch.set_float32_matmul_precision('high')
    cli_main()