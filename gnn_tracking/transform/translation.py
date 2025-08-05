
import math
from typing import Any, Sequence, Union, Optional

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

from _types import TwoKeyTuple

class TranslateCartesianGraph(BaseTransform):

    x_dist : float
    y_dist : float
    keys_to_translate : Sequence[TwoKeyTuple]
    scales : Sequence[float]
    def __init__(
            self, x_index : int, y_index : int,
            x_dist : Union[int, float], y_dist : Union[int, float],
            keys_to_translate : Optional[Union[TwoKeyTuple, Sequence[TwoKeyTuple]]],
            scales : Optional[Union[float, Sequence[float]]]=None):

        assert 0 <= x_index
        assert 0 <= y_index
        assert x_index != y_index

        self.x_index = x_index
        self.y_index = y_index

        self.x_dist = x_dist
        self.y_dist = y_dist
        if isinstance(keys_to_translate, tuple):
            keys_to_translate = [keys_to_translate]

        if scales is not None and isinstance(scales, float):
            scales = [scales]

        if scales is not None:
            assert isinstance(keys_to_translate, list) and isinstance(scales, list)
            assert len(keys_to_translate) == len(scales), "If scales is given as a list, it must be the same size as keys_to_translate"
            self.scales = scales
        else:
            self.scales = [1.0] if keys_to_translate is None else [1.0] * len(keys_to_translate)

        assert isinstance(keys_to_translate, list)
        self.keys_to_translate = keys_to_translate

    def forward(self, data : Any) -> Any:

        assert isinstance(data, Data)
        assert isinstance(data.x, Tensor)

        data.x[:, self.x_index] = data.x[:, self.x_index] + self.x_dist
        data.x[:, self.y_index] = data.x[:, self.y_index] + self.y_dist

        if self.keys_to_translate is not None:
            for (x_key, y_key), scale in zip(self.keys_to_translate, self.scales):

                data[x_key] = data[x_key] + (self.x_dist * scale)
                data[y_key] = data[y_key] + (self.y_dist * scale)
    
        return data