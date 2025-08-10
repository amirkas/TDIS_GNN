

import os
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
import matplotlib.pyplot as plt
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
from torchinfo import summary
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import auc
from sklearn.metrics import PrecisionRecallDisplay

from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader


import ray.cloudpickle as pickle

from gnn_tracking.models.tdis_grnn import TdisGRNN
from prepare_dataset import TdisDataset
from analysis import OutputGraphs

RESULTS_ROOT = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/runs_v2"
RESULTS_TRIAL_PREFIX = "run"

NUM_EPOCHS = 100
BATCH_SIZE = 5
BATCH_KEYS = ['x', 'pos', 'edge_index', 'edge_label_index']

train_config = {
    "lr" : 1e-3,
    "patience" : 10,
    "weight_decay": 1e-5,
    "tau" : 4,
    "tau_factor" : 0.985,
    "tau_end" : 0.5,
    "tau_epochs_before_update": 1,
    "pos_weight_factor": 1,
}

example_plane = 5
example_threshold = 0.5

def curr_run_dir(model : torch.nn.Module):

    i = 1
    while True:
        trial_dir = os.path.join(RESULTS_ROOT, f"{model.__class__.__name__}", f"{RESULTS_TRIAL_PREFIX}_{i}")
        if not os.path.exists(trial_dir):
            return os.path.join(RESULTS_ROOT, f"{model.__class__.__name__}", f"{RESULTS_TRIAL_PREFIX}_{i}")
        i += 1

def curr_state_dict_path(model : torch.nn.Module):

    dir = curr_run_dir(model)
    return os.path.join('state_dict.pth')

def get_roc_fig(
        train_fpr=None, train_tpr=None,
        valid_fpr=None, valid_tpr=None,
        test_fpr=None, test_tpr=None
        ):
    

    # trial_dir = curr_trial_dir()
    # filepath = osp.join(trial_dir, f"roc_{epoch_num}.pdf")
    fig, ax = plt.subplots()
    
    if train_fpr is not None and train_tpr is not None:
        train_roc_auc = auc(train_fpr, train_tpr)
        ax.plot(train_fpr, train_tpr, label='Train ROC AUC = %0.2f' % train_roc_auc)

    if valid_fpr is not None and valid_tpr is not None:
        valid_roc_auc = auc(valid_fpr, valid_tpr)
        ax.plot(valid_fpr, valid_tpr, label='Validation ROC AUC = %0.2f' % valid_roc_auc)

    if test_fpr is not None and test_tpr is not None:
        valid_roc_auc = auc(test_fpr, test_tpr)
        ax.plot(test_fpr, test_tpr, label='Test ROC AUC = %0.2f' % valid_roc_auc)
    
    ax.plot([0, 1], [0, 1], 'k--', label='Random Guessing')
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve for TDIS Edge Prediction')
    fig.legend()
    return fig

def get_score_histogram(scores : Tensor, epoch : int):

    fig, ax = plt.subplots()
    fig.set_dpi(300)

    ax.set_title(f'Histogram of predicted edge scores at epoch {epoch}')
    ax.hist(scores.cpu().detach().numpy(), bins=20)

    return fig

def train_tdis(config):


    model = TdisGRNN(
        in_state_dim=3,
        out_state_dim=128,
        equivariant_edge_dim=3,
        num_subgraphs=21,
        num_iters=1,
        attention_heads=1,
        hidden_state_mlp_dims=[32, 64, 64, 128],
        residual=True,
        bias=False
    ).cuda()

    curr_run_log_dir = curr_run_dir(model)

    run_writer = SummaryWriter(log_dir=curr_run_log_dir)

    # device = "cpu"
    # if torch.cuda.is_available():
    #     device = "cuda:0"
    #     if torch.cuda.device_count() > 1:
    #         model = nn.DataParallel(model)
    # model.to(device)

    criterion = F.binary_cross_entropy_with_logits

    optimizer = torch.optim.AdamW(
        model.parameters(),
        betas=(0.55, 0.65),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        eps=1e-8
    )

    # optimizer = optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=config['patience'],
        threshold=1e-4
    )

    start_epoch = 0
    
    dataset = TdisDataset(root="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/data")
    dataset = dataset.shuffle(return_perm=False)

    assert isinstance(dataset, Dataset)
    train_dataset = dataset.index_select(slice(None, 160, None))
    valid_dataset = dataset.index_select(slice(160, None, None))

    train_loader = DataLoader(dataset=train_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS)
    validation_loader = DataLoader(dataset=valid_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS)

    tau = config['tau']
    tau_factor = config['tau_factor']
    tau_end = config['tau_end']
    tau_epochs_before_update = config['tau_epochs_before_update']
    pos_weight_factor = config['pos_weight_factor']

    tau_step = (tau - tau_end) / NUM_EPOCHS

    num_pos_edges = 0
    num_neg_edges = 0
    for d in dataset:
        num_pos_edges += torch.nonzero(d.edge_labels).sum()
        num_neg_edges += torch.nonzero(d.edge_labels == 0).sum()

    pos_weight = torch.Tensor(pos_weight_factor * num_neg_edges / num_pos_edges)

    run_writer.add_text('ModelConfig', str(summary(model)))
    run_writer.add_text(
        'SoftmaxTemp',
        (
            f"Start temperature: {tau}\n"
            f"Temperature Growth Factor: {tau_factor}\n"
            f"Epochs before temp update: {tau_epochs_before_update}\n"
            f"Tau end: {tau_end}"
        ),
    )
    run_writer.add_text('Optimizer', str(optimizer))

    for epoch in range(start_epoch, NUM_EPOCHS):

        running_loss = 0.0
        epoch_steps = 0

        acc_metric = BinaryAccuracy()
        prec_metric = BinaryPrecision()
        # recall_metric = BinaryRecall()
        # f1_metric = BinaryF1Score()
        auroc_metric = BinaryAUROC()
        auprc_metric = BinaryAUPRC()

        train_auroc = 0
        train_auprc = 0
        train_accuracy = 0
        train_precision = 0
        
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
            out_with_probs = model.decoder(z, edge_index, temperature=tau, output_type='probs', as_one_hot=False).float()

            loss = criterion(out, edge_labels, pos_weight=pos_weight)

            if (len(train_loader) * epoch + epoch_steps) % 5 == 0:
                run_writer.add_scalar('Loss/train_per_5_batches', loss.item(), len(train_loader) * epoch + epoch_steps)

            running_loss += loss.item()

            acc_metric.update(out_with_probs, edge_labels)
            prec_metric.update(out_with_probs, edge_labels)
            # recall_metric.update(out_with_probs, edge_labels)
            # f1_metric.update(out_with_probs, edge_labels)
            auroc_metric.update(out_with_probs, edge_labels)
            auprc_metric.update(out_with_probs, edge_labels)


            train_accuracy += acc_metric.compute().item()
            train_precision += prec_metric.compute().item()
            # recall += recall_metric.compute().item()
            # f1_score += f1_metric.compute().item()
            train_auroc += auroc_metric.compute().item()
            train_auprc += auprc_metric.compute().item()

            loss.backward()
            optimizer.step()

            epoch_steps += 1

        run_writer.add_scalar('Temperature', tau, epoch)
        run_writer.add_scalar('Loss/train', running_loss / epoch_steps, epoch)
        run_writer.add_scalar('Accuracy/train', train_accuracy / epoch_steps, epoch)
        run_writer.add_scalar('Precision/train', train_precision / epoch_steps, epoch)
        run_writer.add_scalar('AUROC/train', train_auroc / epoch_steps, epoch)
        run_writer.add_scalar('AUPRC/train', train_auprc / epoch_steps, epoch)

        pr_fig, pr_ax = plt.subplots()
        pr_ax.set_title(f'Precision-Recall at epoch {epoch}')
        pr_fig.set_dpi(300)

        _ = PrecisionRecallDisplay.from_predictions(
            edge_labels.cpu().detach().numpy(),
            out_with_probs.cpu().detach().numpy(),
            plot_chance_level=True,
            ax=pr_ax,
        )
        run_writer.add_figure('PrecisionRecallCurve/train', pr_fig, epoch)
        plt.close()
        # run_writer.add_pr_curve(
        #     'PrecisionRecall/train',
        #     edge_labels.cpu().detach().numpy(),
        #     out_with_probs.cpu().detach().numpy(),
        #     epoch,
        #     num_thresholds=300
        # )

        # Validation loss
        val_loss = 0.0
        val_steps = 0

        valid_auroc = 0
        valid_auprc = 0
        valid_accuracy = 0
        valid_precision = 0
        recall = 0
        f1_score = 0
        acc_metric = BinaryAccuracy()
        prec_metric = BinaryPrecision()
        # recall_metric = BinaryRecall()
        # f1_metric = BinaryF1Score()
        auroc_metric = BinaryAUROC()
        auprc_metric = BinaryAUPRC()

        model.eval()

        for i, data in enumerate(validation_loader, 0):
            with torch.no_grad():



                initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

                x = data.x.float().cuda()
                edge_index = data.edge_index.cuda()
                position = data.pos_euclidian.float().cuda()
                edge_attr = data.edge_attr.cuda()
                edge_labels = data.edge_labels.cuda()

                z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
                out = model.decoder(z, edge_index, temperature=tau, output_type='logits', as_one_hot=False)
                out_with_probs = model.decoder(z, edge_index, temperature=tau, output_type='probs', as_one_hot=False).float()
                # one_hot_out = model.decoder(z, edge_index, temperature=tau, output_type='probs', as_one_hot=True)

                loss = criterion(out, edge_labels, pos_weight=pos_weight)
                val_loss += loss.cpu().numpy()

                acc_metric.update(out_with_probs, edge_labels)
                prec_metric.update(out_with_probs, edge_labels)
                # recall_metric.update(out_with_probs, edge_labels)
                # f1_metric.update(out_with_probs, edge_labels)
                auroc_metric.update(out_with_probs, edge_labels)
                auprc_metric.update(out_with_probs, edge_labels)


                valid_accuracy += acc_metric.compute().item()
                valid_precision += prec_metric.compute().item()
                # recall += recall_metric.compute().item()
                # f1_score += f1_metric.compute().item()
                valid_auroc += auroc_metric.compute().item()
                valid_auprc += auprc_metric.compute().item()
                
                val_steps += 1

        run_writer.add_scalar('Loss/valid', val_loss / val_steps, epoch)
        run_writer.add_scalar('Accuracy/valid', valid_accuracy / val_steps, epoch)
        run_writer.add_scalar('Precision/valid', valid_precision / val_steps, epoch)
        run_writer.add_scalar('AUROC/valid', valid_auroc / val_steps, epoch)
        run_writer.add_scalar('AUPRC/valid', valid_auprc / val_steps, epoch)

        pr_fig, pr_ax = plt.subplots()
        pr_ax.set_title(f'Precision-Recall at epoch {epoch}')
        pr_fig.set_dpi(300)

        _ = PrecisionRecallDisplay.from_predictions(
            edge_labels.cpu().detach().numpy(),
            out_with_probs.cpu().detach().numpy(),
            plot_chance_level=True,
            ax=pr_ax,
        )
        run_writer.add_figure('PrecisionRecallCurve/valid', pr_fig, epoch)

        score_hist = get_score_histogram(out_with_probs, epoch)

        run_writer.add_figure('PredictedScores/valid', score_hist, epoch, close=True)
        # run_writer.add_histogram('PredictedScores/valid/Segmented', one_hot_out.cpu().detach(), epoch)
        
        plt.close()
        # run_writer.add_pr_curve(
        #     'PrecisionRecall/Valid',
        #     edge_labels.cpu().detach().numpy(),
        #     out_with_probs.cpu().detach().numpy(),
        #     epoch,
        #     num_thresholds=300
        # )
       
        if epoch % 10 == 0:
            output_graphs = OutputGraphs(data, out_with_probs, edge_labels, threshold=example_threshold)
            # one_hot_output_graphs = OutputGraphs(data, one_hot_out, edge_labels, threshold=0.5)

            plane_fig = output_graphs.plane_fig(example_plane)
            true_fig = output_graphs.plane_true_graph(example_plane)
            pred_fig = output_graphs.plane_predicted_graph(example_plane)
            heatmap_fig = output_graphs.plane_heatmap(example_plane)
            # purity_fig, eff_fig = output_graphs.get_purity_and_eff(example_plane)
            # segmented_plane_fig = one_hot_output_graphs.plane_fig(example_plane)
            # segmented_pred_fig = one_hot_output_graphs.plane_predicted_graph(example_plane)


            run_writer.add_figure(
                f'OutputGraph/Plane_{example_plane}/final_graph',
                plane_fig,
                epoch 
            )
            run_writer.add_figure(
                f'OutputGraph/Plane_{example_plane}/pred_heatmap',
                heatmap_fig,
                epoch 
            )
            # run_writer.add_figure(
            #     f'OutputGraph/Plane_{example_plane}/purity',
            #     purity_fig,
            #     epoch 
            # )
            # run_writer.add_figure(
            #     f'OutputGraph/Plane_{segmented_plane_fig}/segmented_final',
            #     purity_fig,
            #     epoch 
            # )
            # run_writer.add_figure(
            #     f'OutputGraph/Plane_{example_plane}/segmented_predictions',
            #     segmented_plane_fig,
            #     epoch 
            # )
            # run_writer.add_figure(
            #     f'OutputGraph/Plane_{example_plane}/efficiency',
            #     segmented_pred_fig,
            #     epoch 
            # )
            run_writer.add_figure(
                f'OutputGraph/Plane_{example_plane}/true_graph',
                true_fig,
                epoch 
            )
            run_writer.add_figure(
                f'OutputGraph/Plane_{example_plane}/pred_graph',
                pred_fig,
                epoch 
            )
        
        scheduler.step(val_loss / val_steps) 

        if epoch % tau_epochs_before_update == 0:
            tau *= tau_factor

    torch.save(model.state_dict(), os.path.join(curr_run_log_dir, "model_state_dict.pth"))



if __name__ == "__main__":

    # train_tdis(train_config)

    train_tdis(train_config)
        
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
        #             "accuracy" : valid_accuracy / val_steps,
        #             "precision" : valid_precision / val_steps,
        #             # "recall" : recall / val_steps,
        #             # "f1 score" : f1_score / val_steps,
        #             "AU-ROC": valid_auroc / val_steps,
        #             "AU-PRC" : valid_auprc / val_steps
        #         },
        #         checkpoint=checkpoint,
        #     )
            
        #     if epoch % tau_epochs_before_update == 0:
        #         tau *= tau_factor