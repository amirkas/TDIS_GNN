from typing import Optional


import torch
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_curve, roc_auc_score


import matplotlib.pyplot as plt

def plot_eff_and_purity_vs_thresh(dataset, savefile : Optional[str] = None, plot_intersection : bool = False):

    truth_labels_tensor_lst = []
    pred_labels_tensor_lst = []

    for data in dataset:

        truth_labels_tensor_lst.append(data.edge_labels.cpu().detach())
        pred_labels_tensor_lst.append(data.predictions.cpu().detach())

    truth_labels = torch.cat(truth_labels_tensor_lst).cpu().detach().numpy().astype(int)
    pred_labels = torch.cat(pred_labels_tensor_lst).cpu().detach().numpy().astype(float)

    precision, recall, thresholds = precision_recall_curve(truth_labels, pred_labels)

    fig, ax = plt.subplots()

    if plot_intersection:
        abs_diff = np.abs(precision - recall)

        intersection_index = np.argmin(abs_diff)
        intersection_value = min(precision[:-1][intersection_index], recall[:-1][intersection_index])
        intersection_thresh = thresholds[intersection_index]

        ax.vlines(intersection_thresh, ymin=0, ymax=intersection_value, linestyles='dashed')
        ax.hlines(intersection_value, xmin=0, xmax=intersection_thresh, linestyles='dashed')

        ax.text(intersection_thresh + 0.07, 0.07*(ax.get_ylim()[1] - ax.get_ylim()[0]),
        f"{intersection_thresh:.2f}", ha='center', va='top', backgroundcolor='none')

        # Y label (right of vertical line, inside frame)
        ax.text(0.05*(ax.get_xlim()[1] - ax.get_xlim()[0]), intersection_value - 0.07,
                f"{intersection_value:.2f}", ha='left', va='center', backgroundcolor='none')
    
    



    ax.plot(thresholds, precision[:-1], label='purity', lw=2)
    ax.plot(thresholds, recall[:-1], label='efficiency', lw=2)
    ax.set_xlabel('Threshold on edge scores', fontsize=15)
    ax.set_ylabel('Purity / Efficiency', fontsize=15)
    ax.set_title('Purity & Efficiency vs Score Threshold')
    
    # ax.set_xticks(ticks=[intersection_thresh], labels=[f'{intersection_thresh}'])
    # ax.set_yticks(ticks=[intersection_value], labels=[f'{intersection_value}'])

    # ax.annotate(f"{intersection_thresh:.2f}",
    #         xy=(intersection_thresh, 0), xycoords=('data', 'axes fraction'),
    #         xytext=(0, -5), textcoords='offset points',
    #         ha='center', va='top')

    # ax.annotate(f"{intersection_value:.2f}",
    #             xy=(0, intersection_value), xycoords=('axes fraction', 'data'),
    #             xytext=(-5, 0), textcoords='offset points',
    #             ha='right', va='center')
    
    # ax.text(intersection_thresh + 0.07, 0.07*(ax.get_ylim()[1] - ax.get_ylim()[0]),
    #     f"{intersection_thresh:.2f}", ha='center', va='top', backgroundcolor='none')

    # # Y label (right of vertical line, inside frame)
    # ax.text(0.05*(ax.get_xlim()[1] - ax.get_xlim()[0]), intersection_value - 0.07,
    #         f"{intersection_value:.2f}", ha='left', va='center', backgroundcolor='none')

    fig.legend(fontsize=10)
    ax.grid()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if savefile is not None:
        plt.savefig(savefile)

    plt.close()

    return fig

def plot_precision_recall_curve(dataset, savefile : Optional[str] = None):

    truth_labels_tensor_lst = []
    pred_labels_tensor_lst = []

    for data in dataset:

        truth_labels_tensor_lst.append(data.edge_labels.cpu().detach())
        pred_labels_tensor_lst.append(data.predictions.cpu().detach())

    truth_labels = torch.cat(truth_labels_tensor_lst).cpu().detach().numpy().astype(int)
    pred_labels = torch.cat(pred_labels_tensor_lst).cpu().detach().numpy().astype(float)

    precision, recall, thresholds = precision_recall_curve(truth_labels, pred_labels)
    auprc = average_precision_score(truth_labels, pred_labels)

    baseline = sum(truth_labels) / len(truth_labels)


    fig, ax = plt.subplots()

    ax.plot(recall, precision, label=f'AUPRC={auprc:.2f}\nBaseline AUPRC={baseline:.2f}',lw=2)

    ax.set_title('Precision-Recall Curve')
    ax.set_xlabel('Recall', fontsize=15)
    ax.set_ylabel('Precision', fontsize=15)
    fig.legend(fontsize=10)
    ax.grid()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if savefile is not None:
        plt.savefig(savefile)

    plt.close()

    return fig


def plot_ROC(dataset, savefile : Optional[str] = None):

    truth_labels_tensor_lst = []
    pred_labels_tensor_lst = []

    for data in dataset:

        truth_labels_tensor_lst.append(data.edge_labels.cpu().detach())
        pred_labels_tensor_lst.append(data.predictions.cpu().detach())

    truth_labels = torch.cat(truth_labels_tensor_lst).cpu().detach().numpy().astype(int)
    pred_labels = torch.cat(pred_labels_tensor_lst).cpu().detach().numpy().astype(float)

    fpr, tpr, thresholds = roc_curve(truth_labels, pred_labels)
    auroc = roc_auc_score(truth_labels, pred_labels)

    baseline = sum(truth_labels) / len(truth_labels)


    fig, ax = plt.subplots()

    ax.plot(fpr, tpr, label=f'AUROC={auroc:.2f}',lw=2)

    ax.set_title('ROC Curve')
    ax.set_xlabel('False Positive Rate', fontsize=15)
    ax.set_ylabel('True Positive Rate', fontsize=15)
    fig.legend(fontsize=10)
    ax.grid()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if savefile is not None:
        plt.savefig(savefile)

    plt.close()

    return fig


def plot_seperation(dataset, savefile : Optional[str] = None):

    truth_labels_tensor_lst = []
    pred_labels_tensor_lst = []

    for data in dataset:

        truth_labels_tensor_lst.append(data.edge_labels.cpu().detach())
        pred_labels_tensor_lst.append(data.predictions.cpu().detach())

    truth_labels = torch.cat(truth_labels_tensor_lst).cpu().detach().numpy().astype(int)
    pred_labels = torch.cat(pred_labels_tensor_lst).cpu().detach().numpy().astype(float)

    plt.clf()
    labels, predictions = np.array(truth_labels), np.array(pred_labels)
    plt.hist(predictions[np.where(labels==0)], bins=25, histtype="step", label="Fake edges", log=True)
    plt.hist(predictions[np.where(labels==1)], bins=25, histtype="step", label="True edges", log=True)
    plt.legend(fontsize=10)
    plt.title("Prediciton Seperation")
    plt.xlabel("Model Prediction", fontsize=15)
    plt.ylabel("Frequency", fontsize=15)
    # plt.xlim(xlimit)
    # plt.ylim(ylimit)

    if savefile is not None:
        plt.savefig(savefile)


