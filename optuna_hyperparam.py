

import os
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torcheval.metrics import (
    BinaryPrecision,
    BinaryAccuracy,
    BinaryF1Score,
    BinaryAUROC,
    BinaryAUPRC,
    BinaryRecall,
)
import optuna
from optuna.trial import Trial
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader

from gnn_tracking.models.tdis_grnn import TdisGRNN
from prepare_dataset import TdisDataset

NUM_EPOCHS = 10
BATCH_SIZE = 2
BATCH_KEYS = ['x', 'pos', 'edge_index', 'edge_label_index']

def train_tdis(trial : Trial):


    model = TdisGRNN(
        in_state_dim=3,
        out_state_dim=64,
        equivariant_edge_dim=3,
        num_subgraphs=21,
        num_iters=1,
        attention_heads=1,
        hidden_state_mlp_dims=[32, 64, 128],
        residual=True,
        bias=False
    )

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
        if torch.cuda.device_count() > 1:
            net = nn.DataParallel(model)
    model.to(device)

    criterion = F.binary_cross_entropy_with_logits

    optimizer = torch.optim.AdamW(
        model.parameters(),
        betas=(0.9, 0.999),
        lr=trial.suggest_float('lr', 1e-5, 1e-3, log=True),
        weight_decay=trial.suggest_float('weight_decay', 1e-7, 1e-5, log=True),
        eps=1e-8
    )

    # optimizer = optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=trial.suggest_int('patience', 1, 5),
        threshold=1e-4
    )

    # checkpoint = get_checkpoint()
    # if checkpoint:
    #     with checkpoint.as_directory() as checkpoint_dir:
    #         data_path = Path(checkpoint_dir) / "data.pkl"
    #         with open(data_path, "rb") as fp:
    #             checkpoint_state = pickle.load(fp)
    #         start_epoch = checkpoint_state["epoch"]
    #         tau = checkpoint_state["tau"]
    #         model.load_state_dict(checkpoint_state["model_state_dict"])
    #         optimizer.load_state_dict(checkpoint_state["optimizer_state_dict"])
    #         scheduler.load_state_dict(checkpoint_state["scheduler_state_dict"])
    # else:
    #     start_epoch = 0
    

    dataset = TdisDataset(root="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/data")
    dataset = dataset.shuffle(return_perm=False)

    assert isinstance(dataset, Dataset)
    train_dataset = dataset.index_select(slice(None, 160, None))
    valid_dataset = dataset.index_select(slice(160, None, None))

    train_loader = DataLoader(dataset=train_dataset, shuffle=True, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS)
    validation_loader = DataLoader(dataset=valid_dataset, shuffle=True, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS)

    tau = trial.suggest_float('tau', 1, 10)
    tau_factor = trial.suggest_float('tau_factor', 0.97, 0.999)
    tau_epochs_before_update = trial.suggest_int('tau_epochs_before_update', 1, 5)
    pos_weight_factor = trial.suggest_float('pos_weight_factor', 0.2, 2, log=True)

    num_pos_edges = 0
    num_neg_edges = 0
    for d in dataset:
        num_pos_edges += torch.nonzero(d.edge_labels).sum()
        num_neg_edges += torch.nonzero(d.edge_labels == 0).sum()

    pos_weight = torch.Tensor(pos_weight_factor * num_neg_edges / num_pos_edges)

    auprc_metric = BinaryAUPRC()

    auprc = 0

    for epoch in range(1, NUM_EPOCHS + 1):

        running_loss = 0.0
        epoch_steps = 0
    
        model.train()
        for i, data in enumerate(train_loader, 0):

            optimizer.zero_grad()

            initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

            x = data.x.float().cuda()
            x.requires_grad_()
            
            edge_index = data.edge_index.cuda()
            position = data.pos_euclidian.float().cuda()
            edge_attr = data.edge_attr.cuda()
            edge_attr.requires_grad_()
            edge_labels = data.edge_labels.cuda()

            z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
            out = model.decoder(z, edge_index, temperature=tau, output_type='logits', as_one_hot=False)
            out_with_probs = model.decoder(z, edge_index, temperature=1, output_type='probs', as_one_hot=False).float()

            loss = criterion(out, edge_labels, pos_weight=pos_weight)

            

            auprc_metric.update(out_with_probs, edge_labels)
            auprc = auprc_metric.compute().item()

            trial.report(auprc, epoch * len(train_loader) + epoch_steps)

            loss.backward()
            optimizer.step()

            epoch_steps += 1

        if epoch % tau_epochs_before_update == 0:
            tau *= tau_factor

            # # print statistics
            # running_loss += loss.item()
            
            # if i % 2000 == 1999:  # print every 2000 mini-batches
            #     print(
            #         "[%d, %5d] loss: %.3f"
            #         % (epoch + 1, i + 1, running_loss / epoch_steps)
            #     )
            #     running_loss = 0.0

    return auprc

        # # Validation loss
        # val_loss = 0.0
        # val_steps = 0

        # auroc = 0
        # auprc = 0
        # accuracy = 0
        # precision = 0
        # recall = 0
        # f1_score = 0
        # acc_metric = BinaryAccuracy()
        # prec_metric = BinaryPrecision()
        # # recall_metric = BinaryRecall()
        # # f1_metric = BinaryF1Score()
        # auroc_metric = BinaryAUROC()
        # auprc_metric = BinaryAUPRC()

        # model.eval()
        # for i, data in enumerate(validation_loader, 0):
        #     with torch.no_grad():

        #         initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

        #         x = data.x.float().cuda()
        #         edge_index = data.edge_index.cuda()
        #         position = data.pos_euclidian.float().cuda()
        #         edge_attr = data.edge_attr.cuda()
        #         edge_labels = data.edge_labels.cuda()

        #         z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
        #         out = model.decoder(z, edge_index, temperature=tau, output_type='logits', as_one_hot=False)
        #         out_with_probs = model.decoder(z, edge_index, temperature=1, output_type='probs', as_one_hot=False).float()

        #         loss = criterion(out, edge_labels, pos_weight=pos_weight)
        #         val_loss += loss.cpu().numpy()

        #         acc_metric.update(out_with_probs, edge_labels)
        #         prec_metric.update(out_with_probs, edge_labels)
        #         # recall_metric.update(out_with_probs, edge_labels)
        #         # f1_metric.update(out_with_probs, edge_labels)
        #         auroc_metric.update(out_with_probs, edge_labels)
        #         auprc_metric.update(out_with_probs, edge_labels)


        #         accuracy += acc_metric.compute().item()
        #         precision += prec_metric.compute().item()
        #         # recall += recall_metric.compute().item()
        #         # f1_score += f1_metric.compute().item()
        #         auroc += auroc_metric.compute().item()
        #         auprc += auprc_metric.compute().item()
                
        #         val_steps += 1

        # checkpoint_data = {
        #     "epoch": epoch,
        #     "tau": tau,
        #     "net_state_dict": model.state_dict(),
        #     "optimizer_state_dict": optimizer.state_dict(),
        #     "scheduler_state_dict": scheduler.state_dict(),
        # }

        # with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
        #     path = os.path.join(temp_checkpoint_dir, "checkpoint.pt")
        #     torch.save(
        #         (model.state_dict(), optimizer.state_dict()), path
        #     )
        #     checkpoint = tune.Checkpoint.from_directory(temp_checkpoint_dir)
        #     tune.report(
        #         {
        #             "loss": val_loss / val_steps,
        #             "accuracy" : accuracy / val_steps,
        #             "precision" : precision / val_steps,
        #             # "recall" : recall / val_steps,
        #             # "f1 score" : f1_score / val_steps,
        #             "AU-ROC": auroc / val_steps,
        #             "AU-PRC" : auprc / val_steps
        #         },
        #         checkpoint=checkpoint,
        #     )
            
        #     if epoch % tau_epochs_before_update == 0:
        #         tau *= tau_factor
            
def main():


    study = optuna.create_study(direction='minimize')
    optuna.logging.set_verbosity(optuna.logging.INFO)
    study.optimize(train_tdis, n_trials=20, show_progress_bar=True)
    print("Best Hyperparameters:", study.best_params)
    # config = {
    #     "lr" : tune.loguniform(1e-4, 5e-2),
    #     "patience" : tune.choice([1, 5]),
    #     "weight_decay": tune.loguniform(1e-5, 1e-4),
    #     "tau" : tune.uniform(3, 7),
    #     "tau_factor" : tune.uniform(0.9, 0.999),
    #     "tau_epochs_before_update": tune.choice([1, 2, 3, 4, 5]),
    #     "pos_weight_factor": tune.loguniform(0.3, 3),
    # }
    # algo = OptunaSearch()
    # scheduler = ASHAScheduler(
    #     time_attr="training_iteration",
    #     max_t=NUM_EPOCHS,
    #     grace_period=1,
    #     reduction_factor=2,
    # )
    # tuner = tune.Tuner(  # ③
    #     tune.with_resources(
    #         train_tdis,
    #         resources={"cpu": 32, "gpu": 1}
    #     ),
    #     tune_config=tune.TuneConfig(
    #         metric="loss",
    #         mode="min",
    #         search_alg=algo,
    #         scheduler=scheduler,
    #         num_samples=20,
    #     ),
    #     run_config=tune.RunConfig(
    #         # stop={"training_iteration": 5},
    #         storage_path="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/hyperparam_results",
    #         log_to_file=True
    #     ),
    #     param_space=config,
    # )
    # result = tuner.fit()
    # # result = tune.run(
    # #     train_tdis,
    # #     resources_per_trial={"cpu": 2, "gpu": gpus_per_trial},
    # #     config=config,
    # #     num_samples=num_samples,
    # #     scheduler=scheduler,
    # # )

    # best_trial = result.get_best_result("loss", "min")
    # print(f"Best trial config: {best_trial.config}")
    # assert best_trial.metrics is not None
    # print(f"Best trial final validation loss: {best_trial.metrics['loss']}")
    # print(f"Best trial final validation accuracy: {best_trial.metrics['accuracy']}")
    # print(f"Best trial final validation precision: {best_trial.metrics['precision']}")
    # # print(f"Best trial final validation recall: {best_trial.metrics['recall']}")
    # # print(f"Best trial final validation f1 score: {best_trial.metrics['f1 score']}")
    # print(f"Best trial final validation AU-ROC: {best_trial.metrics['AU-ROC']}")
    # print(f"Best trial final validation AU-PRC: {best_trial.metrics['AU-PRC']}")
    

    # best_trained_model = TdisGRNN(
    #     in_state_dim=3,
    #     out_state_dim=best_trial.config['out_state_dim'],
    #     equivariant_edge_dim=3,
    #     num_subgraphs=21,
    #     num_iters=best_trial.config['num_iters'],
    #     attention_heads=best_trial.config['attention_heads'],
    #     hidden_state_mlp_dims=best_trial.config['hidden_state_mlp_dims'],
    #     residual=True,
    #     bias=False
    # )

if __name__ == "__main__":
    # You can change the number of GPUs per trial here:
    main()




import optuna
