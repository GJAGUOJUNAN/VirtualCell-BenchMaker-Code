import torch,torch_npu
torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
print('PRECISION_OPTION_ACCEPTED')
