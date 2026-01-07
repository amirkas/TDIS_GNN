from dataclasses import dataclass
from typing import Literal

from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryPrecision,
    BinaryAccuracy,
    BinaryJaccardIndex,
    BinaryAUROC,
    AveragePrecision,
    F1Score,
    Recall
)
from torchmetrics import (
    MinMetric,
    MaxMetric,
    MeanMetric,
)


# @dataclass(init=True, kw_only=True)
class Metrics:

    log_precision : bool = True
    log_accuracy : bool = True
    log_auroc : bool = True
    log_average_precision : bool = True
    log_recall : bool = True
    log_jaccard_index : bool = True
    log_f1_score : bool = True
    log_output_min : bool = True
    log_output_max : bool = True
    log_output_mean : bool = True
    log_model_gradient_norms : bool = True
    log_edge_decoder_gradient_norms : bool = True

    def __init__(
        self,
        log_precision : bool = True,
        log_accuracy : bool = True,
        log_auroc : bool = True,
        log_average_precision : bool = True,
        log_recall : bool = True,
        log_jaccard_index : bool = True,
        log_f1_score : bool = True,
        log_output_min : bool = True,
        log_output_max : bool = True,
        log_output_mean : bool = True,
        log_model_gradient_norms : bool = True,
        log_edge_decoder_gradient_norms : bool = True,
    ):
        self.log_precision = log_precision
        self.log_accuracy = log_accuracy
        self.log_auroc = log_auroc
        self.log_average_precision = log_average_precision
        self.log_recall = log_recall
        self.log_jaccard_index = log_jaccard_index
        self.log_f1_score = log_f1_score
        self.log_output_min = log_output_min
        self.log_output_max = log_output_max
        self.log_output_mean = log_output_mean
        self.log_model_gradient_norms = log_model_gradient_norms
        self.log_edge_decoder_gradient_norms = log_edge_decoder_gradient_norms
    
    def metric_collection(self, prefix : Literal['train','validation'] = 'train') -> MetricCollection:

        metric_dict = {}

        if self.log_precision:
            metric_dict['precision'] = BinaryPrecision()
        if self.log_accuracy:
            metric_dict['accuracy'] = BinaryAccuracy()
        if self.log_auroc:
            metric_dict['AUROC'] = BinaryAUROC()
        if self.log_average_precision:
            metric_dict['AUPRC'] = AveragePrecision(task='binary', thresholds=None, validate_args=False, normalization=None)
        if self.log_recall:
            metric_dict['recall'] = Recall(task='binary')
        if self.log_jaccard_index:
            metric_dict['jacard index'] = BinaryJaccardIndex()
        if self.log_f1_score:
            metric_dict['F1 score'] = F1Score(task='binary')
    
        return MetricCollection(metric_dict, prefix=f"{prefix} ")
    
    def output_metric_collection(self, prefix : Literal['train','validation'] = 'train') -> MetricCollection:

        metric_dict = {}

        if self.log_output_min:
            metric_dict['output min'] = MinMetric()
        if self.log_output_max:
            metric_dict['output max'] = MaxMetric()
        if self.log_output_mean:
            metric_dict['output mean'] = MeanMetric()

        return MetricCollection(metric_dict, prefix=f"{prefix} ")


            

        

        











