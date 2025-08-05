import math
from typing import Any, Literal, Sequence, Tuple, Union, Optional

import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

TwoKeyTuple = Tuple[str, str]

def degrees_to_rad(degrees):

    return degrees * 2 * math.pi / 360

def rotation_matrix(angle):

    sin_elem = torch.sin(torch.tensor(angle))
    cos_elem = torch.cos(torch.tensor(angle))

    return torch.Tensor(
        [[cos_elem, -sin_elem],
         [sin_elem, cos_elem]]
    )

class RotateCartesianGraph(BaseTransform):

    angle : float
    _angle_rad : float
    units : Literal['degrees', 'radians'] = 'degrees'
    keys_to_rotate : Sequence[TwoKeyTuple]
    def __init__(self, angle : float, keys_to_rotate : Union[TwoKeyTuple, Sequence[TwoKeyTuple]] ,units : Literal['degrees', 'radians'] = 'degrees'):

        self.angle = angle
        self.units = units

        if isinstance(keys_to_rotate, tuple):
            keys_to_rotate = [keys_to_rotate]

        assert isinstance(keys_to_rotate, list)
        self.keys_to_rotate = keys_to_rotate

        if units == 'degrees':
            self._angle_rad = degrees_to_rad(self.angle)
        else:
            self._angle_rad = self.angle

        self.rot_matrix = rotation_matrix(self._angle_rad)

    def forward(self, data : Any) -> Any:

        assert isinstance(data, Data)
        for (x_key, y_key) in self.keys_to_rotate:

            pos_vec = torch.stack([data[x_key], data[y_key]], dim=0)
            rotated_pos_vec = torch.matmul(self.rot_matrix, pos_vec)
            data[x_key] = rotated_pos_vec[0]
            data[y_key] = rotated_pos_vec[1]
    
        return data
    
class TranslateCartesianGraph(BaseTransform):

    x_dist : float
    y_dist : float
    keys_to_translate : Sequence[TwoKeyTuple]
    scales : Sequence[float]
    def __init__(
            self, x_dist : Union[int, float], y_dist : Union[int, float],
            keys_to_translate : Union[TwoKeyTuple, Sequence[TwoKeyTuple]],
            scales : Optional[Union[float, Sequence[float]]]=None):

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
            self.scales = [1.0] * len(keys_to_translate)

        assert isinstance(keys_to_translate, list)
        self.keys_to_translate = keys_to_translate

    def forward(self, data : Any) -> Any:

        assert isinstance(data, Data)
        for (x_key, y_key), scale in zip(self.keys_to_translate, self.scales):

            data[x_key] = data[x_key] + (self.x_dist * scale)
            data[y_key] = data[y_key] + (self.y_dist * scale)
    
        return data








