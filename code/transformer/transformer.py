import numpy as np
import torch
import torch.nn as nn

# print(torch.__version__)
# print(torch.cuda.is_available())
# print(torch.cuda.get_device_name(0))


def get_len_mask(b: int, max_len: int, feat_lens: torch.Tensor, device: torch.device) -> torch.Tensor:
    
    """
    attn_mask = torch.ones((2, 3, 3), device=device)
    这一句会生成2*3*3 shape的张量,然后元素全是1
    tensor([
        [
            [1., 1., 1.],
            [1., 1., 1.],
            [1., 1., 1.]
        ],

        [
            [1., 1., 1.],
            [1., 1., 1.],
            [1., 1., 1.]
        ]
    ])
    """
    attn_mask = torch.ones((b, max_len, max_len), device=device)
    for i in range(b):
        attn_mask[i, :, :feat_lens[i]] = 0
        """
        切片语法，切片是左闭右开的
        a[1:3]	取下标 1 和 2
        a[:]	取全部元素
        """
    # 转换成布尔类型，0表示false，1表示true
    return attn_mask.to(torch.bool)


def get_subsequent_mask(b: int, max_len: int, device: torch.device) -> torch.Tensor:
    """生成 Decoder 自注意力的因果掩码（上三角矩阵）。
    Returns: shape (b, max_len, max_len)，True 表示未来位置（需屏蔽）
    """
    return torch.triu(torch.ones((b, max_len, max_len), device=device), diagonal=1).to(torch.bool)