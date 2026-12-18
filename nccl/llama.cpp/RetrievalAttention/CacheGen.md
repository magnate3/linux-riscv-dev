

 CacheGen 确实没有像 SmoothQuant 或 QuaRot 那样显式做通道平滑（Channel Smoothing）或旋转变换来消除奇异值，而是采用了「按 Token 独立求最大值量化 + 分层动态比特分配 + 逐通道独立算术编码（Per-Channel CDF）」的策略来间接吸收奇异值的影响。
 
 
 ```
 def torch_quant_vectorized(bins: torch.Tensor, input_groups: torch.Tensor):
    # input_groups shape: [nlayers, ntokens, nchannels]
    MAX = (bins // 2 - 1)[:, None, None]
    max1 = torch.amax(torch.abs(input_groups), dim=-1, keepdim=True) # 沿着 nchannels 维求最大值！
    factor = MAX / max1
    xq = torch.round(input_groups * factor + MAX).to(torch.int8)

 ```
 dim=-1 对应的是 nchannels（num_heads * head_size）。这意味着同一个 Token 的所有通道共用同一个缩放因子 max1
 
 
工程权衡：为什么没加 SmoothQuant / Hadamard 平滑？

• 避免额外矩阵乘开销：KV Cache 压缩（to_bytes）处于推理传输的关键路径上，如果在量化前对每个 Token 做在线旋转矩阵乘或离线校准统计通道平滑因子，不仅会破坏模型无关的即插即用特性，还会增加额外的 GPU 计算延迟；如果做 Per-Channel 量化，又需要为每个块存储庞大的 [nlayers, nchannels] 缩放因子元数据（违背了极致压缩传输体积的初衷），因此源码选择了开销最小的 Per-Token amax + 逐通道算术编码方案。


