
import math
from typing import Any, Literal, Sequence, Union, Optional

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

from _types import TwoKeyTuple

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
    keys_to_rotate : Optional[Sequence[TwoKeyTuple]]
    def __init__(
            self, angle : float, x_index : int, y_index : int,
            keys_to_rotate : Optional[Union[TwoKeyTuple, Sequence[TwoKeyTuple]]] = None,
            units : Literal['degrees', 'radians'] = 'degrees'):

        self.angle = angle
        self.units = units

        assert 0 <= x_index
        assert 0 <= y_index
        assert x_index != y_index

        self.x_index = x_index
        self.y_index = y_index

        if isinstance(keys_to_rotate, tuple):
            keys_to_rotate = [keys_to_rotate]

        self.keys_to_rotate = keys_to_rotate

        if units == 'degrees':
            self._angle_rad = degrees_to_rad(self.angle)
        else:
            self._angle_rad = self.angle

        self.rot_matrix = rotation_matrix(self._angle_rad)

    def forward(self, data : Any) -> Any:

        assert isinstance(data, Data)
        assert isinstance(data.x, Tensor)
        x_vector = data.x[:, self.x_index]
        y_vector = data.x[:, self.y_index]

        pos_matrix = torch.stack([x_vector, y_vector], dim=0)
        rotated_pos_matrix = torch.matmul(self.rot_matrix, pos_matrix)
        rotated_x, rotated_y = rotated_pos_matrix[0], rotated_pos_matrix[1]
        data.x[:, self.x_index] = rotated_x
        data.x[:, self.y_index] = rotated_y
        
        if self.keys_to_rotate is not None:

            for (x_key, y_key) in self.keys_to_rotate:
                
                pos_vec = torch.stack([data[x_key], data[y_key]], dim=0)
                rotated_pos_vec = torch.matmul(self.rot_matrix, pos_vec)
                data[x_key] = rotated_pos_vec[0]
                data[y_key] = rotated_pos_vec[1]
    
        return data