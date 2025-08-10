import os
import math
import os.path as osp

import torch
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score, roc_curve, auc
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import (
    batched_negative_sampling,
    negative_sampling
)
from torch_geometric.transforms import GCNNorm
from torchinfo import summary

from typing import Optional, Dict, Any, Sequence, Union

from graph_builder import create_data_graph
from prepare_dataset import TdisDataset
from analysis import OutputGraphs

from gnn_tracking.models.tdis_grnn import TdisGRNN
from gnn_tracking.models.tdis_equivariant import TdisEquivGNN

RESULTS_ROOT = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/runs"
RESULTS_TRIAL_PREFIX = "run"

# def create_new_trial_dir():

#     i = 0
#     while True:
#         trial_dir = os.path.join(RESULTS_ROOT, f"{RESULTS_TRIAL_PREFIX}_{i}")
#         if not os.path.exists(trial_dir):
#             os.makedirs(trial_dir)
#             return trial_dir
#         i += 1

def model_log_dir(model : torch.nn.Module):

    return os.path.join(RESULTS_ROOT, f"{model.__class__.__name__}")

def curr_run_dir(model : torch.nn.Module):

    i = 1
    while True:
        trial_dir = os.path.join(RESULTS_ROOT, f"{model.__class__.__name__}", f"{RESULTS_TRIAL_PREFIX}_{i}")
        if not os.path.exists(trial_dir):
            return os.path.join(RESULTS_ROOT, f"{model.__class__.__name__}", f"{RESULTS_TRIAL_PREFIX}_{i}")
        i += 1

def plot_loss(train_loss_lst, valid_loss_lst=None, model_params : Optional[Dict[str, Any]] = None):

    trial_dir = curr_run_dir()
    filepath = osp.join(trial_dir, "loss_curve.pdf")

    title = 'Loss vs Training Step'

    if model_params is not None:

        title += f'\n{',\n'.join([str(k) + '=' + str(v) for k, v in model_params.items()])}'

    steps = np.arange(1, len(train_loss_lst) + 1)

    plt.plot(steps, train_loss_lst, label='Train')
    if valid_loss_lst is not None:
        pass
    plt.title(title)
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.yscale('log')

    plt.savefig(filepath)
    plt.close()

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
    # plt.savefig(filepath)
    # plt.close()
    

def log_max_edge_probabilities(probabilities, edge_index, writer, step, direction='out'):
    """
    probabilities: 1D tensor of size [num_edges]
    edge_index: [2, num_edges] tensor
    writer: TensorBoard SummaryWriter
    step: int
    direction: 'out' for per-source node, 'in' for per-target node
    """
    if direction == 'out':
        node_ids = edge_index[0]  # source nodes
    elif direction == 'in':
        node_ids = edge_index[1]  # target nodes
    else:
        raise ValueError("direction must be 'out' or 'in'")

    num_nodes = int(node_ids.max()) + 1
    max_probs = torch.full((num_nodes,), float('-inf'), device=probabilities.device)

    # Reduce using max per node
    max_probs.scatter_reduce_(
        dim=0,
        index=node_ids,
        src=probabilities,
        reduce='amax',
        include_self=True
    )

    # Replace -inf for isolated nodes with 0
    max_probs[max_probs == float('-inf')] = 0

    # Log statistics
    writer.add_scalar(f'max_edge_prob/{direction}_mean', max_probs.mean().item(), step)
    writer.add_scalar(f'max_edge_prob/{direction}_min', max_probs.min().item(), step)
    writer.add_scalar(f'max_edge_prob/{direction}_max', max_probs.max().item(), step)

    return max_probs

def T_scaling(logits, temperature):
  return torch.div(logits, temperature)


def run_model():

    LOG_GRAD_NORMS = False

    LOAD_MODEL = False
    TRAIN_MODEL = True
    SAVE_MODEL = True
    MODEL_STATE_PATH = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/model_3_state.pth"

    NUM_EPOCHS = 100
    BATCH_SIZE = 2

    output_example_graph = True
    output_example_heatmap = True
    output_example_overlapping_nodes = True
    print_degree_list = True
    print_max_degree = True
    output_example_path = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/output/example_9.pdf"
    output_example_true_path = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/output/example_true_9.pdf"
    output_example_pred_path = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/output/example_pred_9.pdf"
    output_example_heatmap_path = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/output/example_heatmap_9.pdf"
    output_example_overlapping_nodes_path = "/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/output/example_overlap_9.pdf"
    example_threshold = 0.5
    example_plane = 5

    assert isinstance(NUM_EPOCHS, int) and NUM_EPOCHS > 0
    assert isinstance(BATCH_SIZE, int) and BATCH_SIZE > 0

    dataset = TdisDataset(root="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/data")
    dataset.shuffle()

    training_data = dataset.index_select(slice(None, 160, None))
    validation_data = dataset.index_select(slice(160, None, None))

    # model_hparams = {
    #     'in_state_dim' : 3,
    #     'out_state_dim' : 64,
    #     'equivariant_edge_dim' : 3,
    #     'num_iters' : 21,
    #     'hidden_state_mlp_dims' : torch.Tensor([16, 64, 64]),
    #     'residual' : True,
    #     'bias' : True
    # }

    model_hparams = {
        'in_state_dim' : 3,
        'out_state_dim' : 64,
        'equivariant_edge_dim' : 3,
        'num_subgraphs' : 21,
        'num_iters' : 1,
        'attention_heads' : 3,
        'hidden_state_mlp_dims' : torch.Tensor([16, 16, 32]),
        'residual' : True,
        'bias' : False
    }

    optimizer_hparams = {
        'lr' : 1e-4,
        'weight_decay' : 1e-6,
        'eps' : 1e-8,
    }

    temp_r = 5e-5
    tau_global_steps_for_update = 1500

    start_tau = 5
    tau_epochs_before_update = 15
    tau_growth_factor = 0.98
    
    # model = TdisEquivGNN(**model_hparams).cuda()
    model = TdisGRNN(**model_hparams).cuda()

    curr_run_log_dir = curr_run_dir(model)

    run_writer = SummaryWriter(log_dir=curr_run_log_dir)
    
    run_writer.add_text('ModelConfig', str(summary(model)))
    run_writer.add_text('SoftmaxTemp', f"Start temperature: {start_tau}\nTemperature Growth Factor: {tau_growth_factor}\nEpochs before temp update: {tau_epochs_before_update}")

    num_no_grad = 0
    num_params = 0
    for param in model.parameters():
        if not param.requires_grad:
            num_no_grad += 1
        num_params += param.numel()
    print("number of elements: ", num_params)
    print("number of no grad parameters: ", num_no_grad)

    if LOAD_MODEL and os.path.exists(MODEL_STATE_PATH):
        model.load_state_dict(torch.load(MODEL_STATE_PATH, weights_only=True))

    # optimizer = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.999), **optimizer_hparams)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.8)

    run_writer.add_text('Optimizer', str(optimizer))

    scheduler_dict = {
        'mode' : 'min',
        'patience' : 10,
        'threshold' : 1e-4
    }
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_dict)

    run_writer.add_text('Scheduler', f"{scheduler.__class__.__name__}: " + str(scheduler_dict))

    criterion = torch.nn.functional.binary_cross_entropy_with_logits

    if BATCH_SIZE == 1:
        train_loader = training_data
        validation_loader = validation_data
    else:
        train_loader = DataLoader(
            dataset=training_data,
            shuffle=True,
            batch_size=BATCH_SIZE,
            follow_batch=['x', 'pos', 'edge_index', 'edge_label_index']
        )
        validation_loader = DataLoader(
            dataset=validation_data,
            shuffle=True,
            batch_size=BATCH_SIZE,
            follow_batch=['x', 'pos', 'edge_index', 'edge_label_index']
        )
    POS_WEIGHT_FACTOR = 0.3
    num_pos_edges = 0
    num_neg_edges = 0
    for d in dataset:
        num_pos_edges += torch.nonzero(d.edge_labels).sum()
        num_neg_edges += torch.nonzero(d.edge_labels == 0).sum()

    pos_weight = torch.Tensor(POS_WEIGHT_FACTOR * num_neg_edges / num_pos_edges)

    train_hparams = {
        'num_epochs' : NUM_EPOCHS,
        'pos_weight_factor' : POS_WEIGHT_FACTOR,
        'pos_weight' : pos_weight.item(),
        'batch_size' : BATCH_SIZE
    }

    hparam_dict = {
        'model' : str(model.__class__.__name__),
        'optimizer' : str(optimizer.__class__.__name__),
        'criterion' : str(criterion.__class__.__name__),
        **model_hparams, **optimizer_hparams, **train_hparams
    }   

    # gcn_norm = GCNNorm(add_self_loops=False)


    run_writer.add_hparams(hparam_dict=hparam_dict, metric_dict={'loss' : 1}, run_name='model')

    train_step = 0
    valid_step = 0

    valid_truth_labels = None


    if TRAIN_MODEL:

        # train_phase_two_step = 0
        # tau = start_tau * max(0.5, math.exp(-temp_r * train_phase_two_step))

        for epoch in range(1, NUM_EPOCHS + 1):


            model.train()
            for data in train_loader:

                optimizer.zero_grad()

                # if train_phase_two_step % tau_global_steps_for_update == 0:
                #     tau = start_tau * max(0.5, math.exp(-temp_r * train_phase_two_step))
                

                # data = gcn_norm(data)
                
                initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

                x = data.x.float().cuda()
                x.requires_grad_()

                edge_index = data.edge_index.cuda()

                position = data.pos_euclidian.float().cuda()

                edge_attr = data.edge_attr.cuda()
                edge_attr.requires_grad_()

                edge_labels = data.edge_labels.cuda()

                

                if isinstance(model, TdisGRNN):
                    z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
                elif isinstance(model, TdisEquivGNN):
                    z = model(x, edge_index, position, edge_attr=edge_attr)                    
                else:
                    raise ValueError
                
                if epoch < NUM_EPOCHS // 2:
                    out = model.decoder(z, edge_index, temperature=tau, segment_to_tracks=False, output_type='logits', as_one_hot=False)
                else:
                    out = model.decoder(z, edge_index, temperature=tau, segment_to_tracks=True, output_type='logits', as_one_hot=False)
                    train_phase_two_step += 1

                run_writer.add_scalar('Output/sum', out.sum().item(), train_step)

                out_with_probs = model.decoder(z, edge_index, temperature=1, output_type='probs', as_one_hot=False)

                max_probs_out = log_max_edge_probabilities(out_with_probs, edge_index, run_writer, train_step, direction='out')
                max_probs_in = log_max_edge_probabilities(out_with_probs, edge_index, run_writer, train_step, direction='in')


                if pos_weight is not None:
                    loss = criterion(out, edge_labels, pos_weight=pos_weight)
                else:
                    loss = criterion(out, edge_labels)

                run_writer.add_scalar('Loss/train_per_sample', loss.item(), train_step)

                train_step += 1
                loss.backward()

                if LOG_GRAD_NORMS:
                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            run_writer.add_scalar(f"grad_norm/{name}", param.grad.norm(), train_step)

                optimizer.step()

            train_pred_labels = []
            train_truth_labels = []

            valid_pred_labels = []
            valid_truth_labels = []

            model.eval()
            for data in train_loader:

                # data = gcn_norm(data)
                
                initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

                x = data.x.float().cuda()

                edge_index = data.edge_index.cuda()

                position = data.pos_euclidian.float().cuda()

                edge_attr = data.edge_attr.cuda()

                edge_labels = data.edge_labels.cuda()

                if isinstance(model, TdisGRNN):
                    z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
                elif isinstance(model, TdisEquivGNN):
                    z = model(x, edge_index, position, edge_attr=edge_attr)
                else:
                    raise ValueError
                out = model.decoder(z, edge_index, temperature=tau, output_type='logits', as_one_hot=False)
                out_with_probs = model.decoder(z, edge_index, temperature=1, output_type='probs', as_one_hot=False)


                train_pred_labels.append(out_with_probs.detach().cpu())
                train_truth_labels.append(edge_labels.detach().cpu())

                valid_step += 1

            train_pred_labels = torch.cat(train_pred_labels, dim=0)
            train_truth_labels = torch.cat(train_truth_labels, dim=0)

            if pos_weight is not None:
                train_loss = criterion(train_pred_labels, train_truth_labels, pos_weight=pos_weight)
            else:
                train_loss = criterion(train_pred_labels, train_truth_labels)

            run_writer.add_scalar('Loss/train', train_loss.item(), epoch)

            train_fpr, train_tpr, _ = roc_curve(train_truth_labels, train_pred_labels)

            roc_fig = get_roc_fig(train_fpr=train_fpr, train_tpr=train_tpr)
            run_writer.add_figure("ROC/train", roc_fig, epoch, close=True)

            run_writer.add_pr_curve('PR/train', train_truth_labels, train_pred_labels)

            for data in validation_loader:

                # data = gcn_norm(data)
                
                initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1).cuda()

                x = data.x.float().cuda()

                edge_index = data.edge_index.cuda()

                position = data.pos_euclidian.float().cuda()

                edge_attr = data.edge_attr.cuda()

                edge_labels = data.edge_labels.cuda()

                if isinstance(model, TdisGRNN):
                    z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
                elif isinstance(model, TdisEquivGNN):
                    z = model(x, edge_index, position, edge_attr=edge_attr)
                else:
                    raise ValueError
                out = model.decoder(z, edge_index, temperature=tau, output_type='logits', as_one_hot=False)
                out_with_probs = model.decoder(z, edge_index, temperature=1, output_type='probs', as_one_hot=False)


                valid_pred_labels.append(out_with_probs.detach().cpu())
                valid_truth_labels.append(edge_labels.detach().cpu())

                valid_step += 1

            valid_pred_labels = torch.cat(valid_pred_labels, dim=0)
            valid_truth_labels = torch.cat(valid_truth_labels, dim=0)


            if pos_weight is not None:
                validation_loss = criterion(valid_pred_labels, valid_truth_labels, pos_weight=pos_weight)
            else:
                validation_loss = criterion(valid_pred_labels, valid_truth_labels)

            valid_loss_value = validation_loss.item()

            run_writer.add_scalar('Loss/valid', valid_loss_value, epoch)

            valid_fpr, valid_tpr, _ = roc_curve(valid_truth_labels, valid_pred_labels)

            roc_fig = get_roc_fig(valid_fpr=valid_fpr, valid_tpr=valid_tpr)
            run_writer.add_figure("ROC/valid", roc_fig, epoch)

            run_writer.add_pr_curve('PR/valid', valid_truth_labels, valid_pred_labels)

            all_roc_fig = get_roc_fig(
                train_fpr=train_fpr,
                train_tpr=train_tpr,
                valid_fpr=valid_fpr,
                valid_tpr=valid_tpr
            )
            run_writer.add_figure("ROC/all", all_roc_fig, epoch)

            scheduler.step(validation_loss) 
        
            lr = optimizer.param_groups[0]['lr']
            run_writer.add_scalar('LR/ReduceOnPlateau', lr, epoch)
            run_writer.add_scalar('SoftmaxTemp', tau, epoch)

            if epoch % tau_epochs_before_update == 0:
                tau *= tau_growth_factor

        if SAVE_MODEL:
            torch.save(model.state_dict(), MODEL_STATE_PATH)

    if output_example_graph or output_example_heatmap:

        model.eval()
        example_data = dataset.get(0)

        initial_nodes = torch.argwhere(example_data.pos_ring == 0).view(-1)

        x = example_data.x.float()

        edge_index = example_data.edge_index

        position = example_data.pos_euclidian.float()

        edge_attr = example_data.edge_attr

        edge_labels = example_data.edge_labels

        z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
        out_with_probs = model.decoder(z, edge_index, output_type='probs', as_one_hot=False)

        output_graphs = OutputGraphs(example_data, out_with_probs, edge_labels, threshold=example_threshold)

        if output_example_graph:
            output_graphs.plane_fig(example_plane, savefile=output_example_path)
            output_graphs.plane_true_graph(example_plane, savefile=output_example_true_path)
            output_graphs.plane_predicted_graph(example_plane, savefile=output_example_pred_path)
        if output_example_heatmap:
            output_graphs.plane_heatmap(example_plane, savefile=output_example_heatmap_path)
        if output_example_overlapping_nodes:
            output_graphs.overlapping_nodes(example_plane, savefile=output_example_overlapping_nodes_path)
        if print_degree_list:
            print(f"node degrees for plane {example_plane}: ", output_graphs.node_degree_lst(example_plane))
        if print_max_degree:
            print(f"Max node degree for plane {example_plane}: ", max(output_graphs.node_degree_lst(example_plane), key=lambda x : x[1]))



    # logits_tensor = torch.cat(logits_list, dim=0)

    # temperature = torch.nn.Parameter(torch.ones(1))

    # temp_criterion = torch.nn.CrossEntropyLoss()
    # temp_optimizer = torch.optim.LBFGS([temperature], lr=0.001, max_iter=10000, line_search_fn='strong_wolf')

    # def _temp_eval():
    #     temp_loss = temp_criterion(T_scaling(logits_tensor, temperature), valid_truth_labels)
    #     temp_loss.backward()

    # temp_optimizer.step(_temp_eval)

    # calibrated_temp = temperature.item()

    # calibrated_logits = T_scaling(logits_tensor, calibrated_temp)
    # calibrated_pred_labels = torch.nn.functional.sigmoid(calibrated_logits)
    
    # assert isinstance(valid_truth_labels, Tensor)
    # calib_valid_fpr, calib_valid_tpr, _ = roc_curve(valid_truth_labels.detach().numpy(), calibrated_pred_labels.detach().numpy())
    # calibrated_roc_fig = get_roc_fig(valid_fpr=calib_valid_fpr, valid_tpr=calib_valid_tpr)

    # writer.add_figure("ROC/calibrated", calibrated_roc_fig, 1)

    run_writer.close()


if __name__ == "__main__":

    run_model()


    # def train(model, training_dataset, optimizer, batch_size : Optional[int] = None, pos_weight : Optional[Tensor] = None, writer : Optional[SummaryWriter] = None):
    #     global step
    #     model.train()

    #     if batch_size is not None:
    #         batched = True
    #         data_iterable = DataLoader(
    #             dataset=training_dataset,
    #             shuffle=True,
    #             batch_size=batch_size,
    #             follow_batch=['x', 'pos', 'edge_index', 'edge_label_index']
    #         )
    #     else:
    #         batched = False
    #         data_iterable = training_dataset

    #     step_modulo = 10 if batch_size is None else max(10 // batch_size, 1)

    #     criterion = torch.nn.functional.binary_cross_entropy_with_logits

    #     gcn_norm = GCNNorm(add_self_loops=False)

    #     loss_lst = []

    #     for data in data_iterable:

    #         optimizer.zero_grad()

    #         data = gcn_norm(data)

    #         # print(data.keys())

    #         #Use argmax instead of argwhere to retain dimensionality 
    #         initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1)
    #         # print("initial nodes shape: ", initial_nodes.shape)
    #         # initial_nodes = initial_nodes.view(data.num_nodes)

    #         # x, edge_label_index = data.pos[:, 0], data.pos[:, 1]

    #         # r = torch.sqrt(torch.square(x) + torch.square(edge_label_index))

    #         # topk = 22 * 10
    #         # if batched:
    #         #     assert isinstance(batch_size, int)
    #         #     topk *= batch_size

    #         # _, initial_nodes = torch.topk(r, topk, largest=False)

    #         x = data.x.float()
    #         x.requires_grad_()


            

    #         edge_index = data.edge_index

    #         position = data.pos_euclidian.float()
    #         # position.requires_grad_()

    #         # adj_y = torch.from_numpy(np.array(data.y)).float()

    #         # edge_label_index = data.edge_label_index

    #         # neg_edge_index = batched_negative_sampling(
    #         #     edge_index=data.edge_index, 
    #         #     batch=data.batch,
    #         #     num_neg_samples=data.edge_label_index.size(1),
    #         #     method='sparse'
    #         # )

    #         edge_label_index = data.edge_label_index

    #         edge_attr = data.edge_attr
    #         edge_attr.requires_grad_()

    #         # edge_label_index = torch.cat(
    #         #     [data.edge_label_index, neg_edge_index],
    #         #     dim=-1,
    #         # )
    #         # num_pos = data.edge_label_index.size(1)
    #         # num_neg = neg_edge_index.size(1)

    #         # edge_labels = torch.cat([
    #         #     torch.ones(num_pos, dtype=torch.float32, device=data.edge_label_index.device),
    #         #     torch.zeros(num_neg, dtype=torch.float32, device=data.edge_label_index.device)
    #         # ], dim=0)

    #         edge_labels = data.edge_labels


    #         z = model(x, edge_index, position, initial_nodes, edge_attr=edge_attr)
    #         out = model.decoder(z, edge_index, sigmoid=False)

    #         # true_src, true_dst = edge_label_index
    #         # edge_logits = (e_scores[true_src] * e_scores[true_dst]).sum(dim=-1)


    #         # num_pos = edge_label_index.sum()
    #         # num_neg = data.edge_index.numel() - num_pos
    #         # pos_weight = torch.tensor([num_neg / num_pos])
    #         # print("pos weight: ", pos_weight)

    #         if pos_weight is not None:
    #             loss = criterion(out, edge_labels, pos_weight=pos_weight)
    #         else:
    #             loss = criterion(out, edge_labels)

    #         loss_value = loss.item()
    #         loss_lst.append(loss_value)

    #         if writer is not None:

    #             writer.add_scalar('Loss/train', loss_value, step)

    #         if step % step_modulo == 0:
    #             print("training at step : ", step)
    #             print("loss: ", loss_value)
    #             print("predicted number of edges", (torch.nn.functional.sigmoid(out) > 0.5).sum())
    #             print("true number of edges: ", edge_labels.sum())
    #             print("")

    #         step += 1
            
    #         loss.backward()

    #         optimizer.step()
            
    #     return loss_lst

    # def test(model, valid_dataset, batch_size : Optional[int] = None):

    #     global step
    #     model.eval()

    #     criterion = torch.nn.functional.binary_cross_entropy_with_logits

    #     if batch_size is not None:
    #         batched = True
    #         data_iterable = DataLoader(
    #             dataset=valid_dataset,
    #             shuffle=True,
    #             batch_size=batch_size,
    #             follow_batch=['x', 'pos', 'edge_index', 'edge_label_index']
    #         )
    #     else:
    #         batched = False
    #         data_iterable = valid_dataset

    #     total_TP = 0
    #     total_TN = 0
    #     total_FP = 0
    #     total_FN = 0

    #     total_roc = 0

    #     pred_label_lst = []
    #     true_label_lst = []

    #     for data in data_iterable:

    #         edge_index = data.edge_index

    #         initial_nodes = torch.argwhere(data.pos_ring == 0).view(-1)
 
    #         edge_attr = data.edge_attr

    #         z = model(data.x.float(), edge_index, data.pos_euclidian.float(), initial_nodes, edge_attr=edge_attr)

    #         pred = model.decoder(z, data.edge_index, sigmoid=True).detach()
    
    #         y = data.edge_labels

    #         loss = criterion()

    #         pred_label_lst.append(pred)
    #         true_label_lst.append(y)

    #         total_roc += roc_auc_score(data.edge_labels.detach().numpy(), pred.numpy())

    #         pred = (pred > 0.5).float()

    #         TP = ((pred == 1) & (y == 1)).sum().item()
    #         TN = ((pred == 0) & (y == 0)).sum().item()
    #         FP = ((pred == 1) & (y == 0)).sum().item()
    #         FN = ((pred == 0) & (y == 1)).sum().item()

    #         total_TP += TP
    #         total_TN += TN
    #         total_FP += FP
    #         total_FN += FN

    #     AVG_ROC = total_roc / len(dataset)
    #     TPR = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0.0 
    #     FPR = total_FP / (total_FP + total_TN) if (total_FP + total_TN) > 0 else 0.0
    #     TNR = total_TN / (total_TN + total_FP) if (total_TN + total_FP) > 0 else 0.0
    #     FNR = total_FN / (total_FN + total_TP) if (total_FN + total_TP) > 0 else 0.0

    #     all_pred = torch.cat(pred_label_lst, dim=0)
    #     all_truth = torch.cat(true_label_lst, dim=0)

    #     print(f"Average ROC: ", AVG_ROC)
    #     print(f"TP: {total_TP}, TN: {total_TN}, FP: {total_FP}, FN: {total_FN}")
    #     print(f"TPR (Recall): {TPR:.4f}")
    #     print(f"FPR: {FPR:.4f}")
    #     print(f"TNR (Specificity): {TNR:.4f}")
    #     print(f"FNR: {FNR:.4f}")

    #     roc_fpr, roc_tpr, _ = roc_curve(all_truth, all_pred) 
    #     return roc_fpr, roc_tpr
    

    # model = TDIS(
    #     in_state_dim=3,
    #     out_state_dim=10,
    #     equivariant_edge_dim=3,
    #     num_subgraphs=21,
    #     hidden_state_mlp_dims=[10, 60, 60],
    #     # hidden_state_mlp_dims=[3, 10, 15, 5],
    #     residual=True,
    #     bias=False)
    
    # optimizer = optimizer = torch.optim.AdamW(
    #     model.parameters(),
    #     lr=0.01,
    #     betas=(0.9, 0.999),
    #     weight_decay=1e-4,
    #     eps=1e-8
    # )

    # writer = SummaryWriter(log_dir='runs')

    # POS_WEIGHT_FACTOR = 1 / 2
    
    # print("cuda available: ", torch.cuda.is_available())
    # print("cude device count", torch.cuda.device_count())
    # curr_device = torch.cuda.current_device()
    # print("curr device: ", curr_device)
    # print("device name: ", torch.cuda.get_device_name(curr_device))


    # num_no_grad = 0
    # num_params = 0
    # for param in model.parameters():
    #     if not param.requires_grad:
    #         num_no_grad += 1
    #     num_params += param.numel()
    # print("number of elements: ", num_params)
    # print("number of no grad parameters: ", num_no_grad)
        
    # dataset = TdisDataset(root="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/data")
    # dataset.shuffle()

    # num_pos_edges = 0
    # num_neg_edges = 0

    # for d in dataset:

    #     num_pos_edges += torch.nonzero(d.edge_labels).sum()
    #     num_neg_edges += torch.nonzero(d.edge_labels == 0).sum()

    # pos_weight = torch.Tensor(POS_WEIGHT_FACTOR * num_pos_edges / num_neg_edges)
    # print("pos weight: ", pos_weight.item())

    # #Generate randomized training and validation datasets
    # training_data = dataset.index_select(slice(None, 160, None))
    # validation_data = dataset.index_select(slice(160, None, None))

    # #Create folder for storing plots and logs for current training trial
    # create_new_trial_dir()

    # model_loss_lst = []

    # train_fpr, train_tpr, valid_fpr, valid_tpr = None, None, None, None

    # epoch = 1
    # for i in range(1, 12):

    #     curr_loss_lst = train(model, training_data, optimizer, pos_weight=pos_weight)
    #     model_loss_lst = model_loss_lst + curr_loss_lst
    #     print(f"epoch {epoch} statistics:")
    #     print(f"training_data statistics:")
    #     train_fpr, train_tpr = test(model, training_data, batch_size=5)
    #     print("validation data statistics")
    #     valid_fpr, valid_tpr = test(model, validation_data, batch_size=5)
    #     epoch += 1

    # save_roc_plot(
    #     epoch, 
    #     train_fpr=train_fpr,
    #     train_tpr=train_tpr,
    #     valid_fpr=valid_fpr,
    #     valid_tpr=valid_tpr
    # )

    # #Save loss plots to trial dir
    # plot_loss(model_loss_lst)




    

