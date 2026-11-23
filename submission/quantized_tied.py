"""Use the packed output weight for tied input embeddings during CPU inference.

No float embedding or second persistent quantized weight is retained. Unpacking
inside forward is temporary. Original safetensors are never modified.
"""
import torch


class PackedTiedEmbedding(torch.nn.Module):
    def __init__(self,head):
        super().__init__()
        # The head is registered exactly once by the parent language model.
        object.__setattr__(self,'_packed_head',head)

    @property
    def weight(self):
        return self._packed_head.weight()

    def forward(self,indices):
        weight=self._packed_head.weight()
        flat=indices.reshape(-1)
        if weight.dtype not in (torch.qint8,torch.quint8):raise ValueError('Expected byte-quantized tied weights')
        # A read-only native byte view avoids copying the entire vocabulary at
        # every decoded token. Only selected rows are materialized below.
        dtype=torch.int8 if weight.dtype==torch.qint8 else torch.uint8
        raw=torch.empty(0,dtype=dtype,device=weight.device).set_(
            weight.untyped_storage(),weight.storage_offset(),weight.shape,weight.stride())
        rows=raw.index_select(0,flat).to(torch.float32)
        if weight.qscheme() in (torch.per_tensor_affine,torch.per_tensor_symmetric):
            rows=(rows-weight.q_zero_point())*weight.q_scale()
        else:
            if weight.q_per_channel_axis()!=0:raise ValueError('Expected output-row quantization')
            zeros=weight.q_per_channel_zero_points().index_select(0,flat).to(torch.float32)
            scales=weight.q_per_channel_scales().index_select(0,flat).to(torch.float32)
            rows=(rows-zeros[:,None])*scales[:,None]
        return rows.reshape(*indices.shape,weight.shape[1])
