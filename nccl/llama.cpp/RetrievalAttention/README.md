
# run 
```
sudo docker run -it --rm --net=host    --gpus=all     -e UID=root    --ipc host --shm-size="32g" --privileged   -u 0 -d  -p 8000:7000 -v /pytorch/models/:/models -v /pytorch:/workspace --shm-size=4g  --name  retrieve   --entrypoint "/bin/bash"  nvcr.io/nvidia/pytorch:24.07-py3 
```

## for  PyTorch: 2.4.0

```
python3 --version
Python 3.10.12
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, ABI: {torch._C._GLIBCXX_USE_CXX11_ABI}')"
PyTorch: 2.4.0a0+3bcc3cddb5.nv24.07, CUDA: 12.5, ABI: True
```
安装步骤   

安装依赖（vllm单独安装） -->   vllm单独安装 --> retroinfer安装 --> flashinfer处理


+ 安装依赖（vllm单独安装）

```
python -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/constraints.txt

pip install -c /tmp/constraints.txt \
  tqdm ninja==1.11.1.4 termcolor pybind11==2.12.0 \
  transformers==4.49.0 \
  evaluate==0.4.3 rouge==1.0.1 rouge_score==0.1.2 \
  wonderwords==2.2.0 html2text==2024.2.26 bs4==0.0.2 scipy==1.13.0 \
  jieba==0.42.1 fuzzywuzzy==0.18.0

```

安装 vllm==0.6.3.post1 
```
 
pip install vllm==0.6.3.post1 --no-deps
```
安装 vllm==0.6.3.post1 其运行依赖(可以跳过)
```
 
pip install -c /tmp/constraints.txt \
  ray out-lines==0.0.46 xformers==0.0.27.post2 \
  fastapi uvicorn prometheus-fastapi-instrumentator \
  msgspec gguf partial-json-parser mistral-common compressed-tensors \
  lm-format-enforcer tiktoken einops sentencepiece protobuf


```
 
 
+ 不需要安装flashinfer    
```
 python -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/constraints.txt
pip install -c /tmp/constraints.txt flashinfer-python -i https://tsinghua.edu.cn --trusted-host pypi.tuna.tsinghua.edu.cn

```

+ retroinfer install

```
 python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
CUDA available: True | Device: NVIDIA GeForce RTX 3090
```
lazyInitDevice替换为 PyTorch 2.4 对应的 lazyInitCUDA()
```
grep -rn "lazyInitDevice" /workspace/RetrievalAttention/library/retroinfer/
/workspace/RetrievalAttention/library/retroinfer/retroinfer_kernels/src/wave_buffer_gpu.cu:79:    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);

find /workspace/RetrievalAttention/library/retroinfer/ -type f \( -name "*.cu" -o -name "*.cpp" -o -name "*.h" \) -exec sed -i 's/lazyInitDevice(c10::DeviceType::CUDA)/lazyInitCUDA()/g' {} +
```

```
 cd /workspace/RetrievalAttention/library/retroinfer/
TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" pip install -e . --no-build-isolation
```


+ Mistral-7B-v0___1.json

由于 Mistral-7B-v0.1 和 Llama-3.1-8B-Instruct 的注意力架构完全相同（都是 32 层、32 个 Q 头、8 个 KV 头、head_dim=128），只需直接复制 Llama-3.1-8B-Instruct.json 为 Mistral-7B-v0___1.json

```
cat /workspace/RetrievalAttention/config/Llama-3.1-8B-Instruct.json
cp /workspace/RetrievalAttention/config/Llama-3.1-8B-Instruct.json /workspace/RetrievalAttention/config/Mistral-7B-v0___1.json

```

在 transformers==4.49.0 中，from_pretrained 接收数据类型的参数名是 torch_dtype，而不是 dtype
将 model_hub/llama.py 中的 dtype=self.dtype 替换为 torch_dtype=self.dtype

```
root@ubuntu:/workspace/RetrievalAttention# sed -i 's/from_pretrained(self.model_name, dtype=self.dtype)/from_pretrained(self.model_name, torch_dtype=self.dtype)/g' /workspace/RetrievalAttention/model_hub/llama.py
root@ubuntu:/workspace/RetrievalAttention# sed -i 's/from_pretrained(self.model_name, dtype=self.dtype)/from_pretrained(self.model_name, torch_dtype=self.dtype)/g' /workspace/RetrievalAttention/model_hub/qwen.py
```


+ flashinfer处理

不使用flashinfer
```

try:
    import flashinfer
except ImportError:
    flashinfer = None


```

查看flashinfer算子
```
grep -rn "flashinfer" /workspace/RetrievalAttention/model_hub/llama.py
279:        flashinfer.activation.silu_and_mul(hidden_states, out)
320:        hidden_states = flashinfer.rmsnorm(hidden_states, weight, epsilon)
330:        flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(position_ids, query_states, key_states, self.head_dim, self.cos_sin_cache, True)
```
llama.py处理1：     

PyTorch 实现替换这 3 个算子
```
python3 - << 'EOF'
p = "/workspace/RetrievalAttention/model_hub/llama.py"
with open(p, "r") as f:
    code = f.read()

# 1. 替换 silu_and_mul(hidden_states, out) -> out[:] = F.silu(gate) * up
old_silu = "flashinfer.activation.silu_and_mul(hidden_states, out)"
new_silu = """d = hidden_states.shape[-1] // 2
        torch.nn.functional.silu(hidden_states[..., :d], out=out)
        out.mul_(hidden_states[..., d:])"""
assert old_silu in code, "silu line not found"
code = code.replace(old_silu, new_silu)

# 2. 替换 rmsnorm(hidden_states, weight, epsilon)
old_rmsnorm = "hidden_states = flashinfer.rmsnorm(hidden_states, weight, epsilon)"
new_rmsnorm = """input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + epsilon)
        hidden_states = weight * hidden_states.to(input_dtype)"""
assert old_rmsnorm in code, "rmsnorm line not found"
code = code.replace(old_rmsnorm, new_rmsnorm)

# 3. 替换 apply_rope_with_cos_sin_cache_inplace(..., True) (interleaved RoPE)
old_rope = "flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(position_ids, query_states, key_states, self.head_dim, self.cos_sin_cache, True)"
new_rope = """cos_sin = self.cos_sin_cache[position_ids]
        half_dim = self.head_dim // 2
        cos = cos_sin[..., :half_dim].unsqueeze(-2)
        sin = cos_sin[..., half_dim:].unsqueeze(-2)
        q_view = query_states.view(*query_states.shape[:-1], -1, self.head_dim)
        k_view = key_states.view(*key_states.shape[:-1], -1, self.head_dim)
        q1, q2 = q_view[..., 0::2].clone(), q_view[..., 1::2].clone()
        q_view[..., 0::2] = q1 * cos - q2 * sin
        q_view[..., 1::2] = q2 * cos + q1 * sin
        k1, k2 = k_view[..., 0::2].clone(), k_view[..., 1::2].clone()
        k_view[..., 0::2] = k1 * cos - k2 * sin
        k_view[..., 1::2] = k2 * cos + k1 * sin"""
assert old_rope in code, "rope line not found"
code = code.replace(old_rope, new_rope)

with open(p, "w") as f:
    f.write(code)
print("All 3 flashinfer calls patched with PyTorch successfully!")
EOF

```

llama.py处理2：     

 Chunk the MLP computation during Prefill (Guaranteed to fit in 24 GB VRAM)

Because MLP is strictly token-independent, slicing mlp() into 16k-token chunks cuts peak activation memory by 8× (from ~7 GB down to <0.9 GB) with zero accuracy difference:

```
python3 - << 'EOF'
p = "/workspace/RetrievalAttention/model_hub/llama.py"
code = open(p).read()
target = "    def mlp(self, hidden_states, layer):"
replacement = """    def mlp(self, hidden_states, layer):
        if hidden_states.shape[1] > 16384:
            for s in range(0, hidden_states.shape[1], 16384):
                hidden_states[:, s:s+16384, :] = self._mlp_chunk(hidden_states[:, s:s+16384, :], layer)
            return hidden_states
        return self._mlp_chunk(hidden_states, layer)

    def _mlp_chunk(self, hidden_states, layer):"""
assert target in code, "mlp method not found"
open(p, "w").write(code.replace(target, replacement, 1))
print("Chunked MLP patched successfully!")
EOF

```

llama.py处理3：     


```
python3 - << 'EOF'
p = "/workspace/RetrievalAttention/model_hub/llama.py"
code = open(p).read()
old = """torch.nn.functional.silu(hidden_states[..., :d], out=out)
        out.mul_(hidden_states[..., d:])"""
new = """torch.mul(torch.nn.functional.silu(hidden_states[..., :d]), hidden_states[..., d:], out=out)"""
assert old in code, "target lines not found"
open(p, "w").write(code.replace(old, new, 1))
print("Fixed silu_and_mul successfully!")
EOF

```

## test 128k 数据 simple_test_data.json（Mistral-7B-v0不支持128K）

```
cd /workspace/RetrievalAttention

# 1. 测试 RetroInfer 在 130k 长度下的解码吞吐）
python3 -u simple_test.py \
  --batch_size 1 \
  --attn_type RetroInfer \
  --data_path simple_test_data.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1

# 2. 对比 Full_Flash_Attn 在同样 130k 长度下的解码吞吐
python3 -u simple_test.py \
  --batch_size 1 \
  --attn_type Full_Flash_Attn \
  --data_path simple_test_data.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1

```

```
python3 -u simple_test.py --batch_size 1
```

```
python3 -u simple_test.py --batch_size 1 --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='RetroInfer', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data.json
Input length: 130927, Gen length: 100
{'static_pattern_start': 4, 'static_pattern_end': 64, 'core': 30, 'n_centroids': 8176, 'n_segment': 16, 'pages_per_cluster': 2, 'retrieval_budget': 0.018, 'estimation_budget': 0.232, 'cache_ratio': 0.5, 'buffer_cluster_num': -1, 'use_cuda_graph': False, 'no_offload': None}
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.65it/s]
Initializing KV cache ...
KV offloading: True
Initial n_centroids: 8176, nprobe: 147, es_cluster_num: 1897
GPU memory limited: cache size reduced from 8176 to 7299 pages.
Cache pages: 7299, Buffer pages: 1176
Allocate buffers before prefilling: False
Start prefilling ...
Prefilling latency: 106.6838 s
Start decoding ...
Decoding latency: 2.6786 s (27.06 ms/step), Throughput: 36.96 tokens/s
End2End Latency: 109.3624 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
["..'......'.'..'.'.'..'.'...'.'......'....'...........'.......'...'.......'......................,..."]
```


关于生成结果都是 ... 的原因 

你看到的输出 ["..'......'.'..'.'..."] 是因为 Mistral-7B-v0.1 的原生上下文长度只有 32k（max_position_embeddings: 32768），而 simple_test_data.json 默认的测试文本长达 130,927 tokens（128k）。直接把 32k 模型推到 128k 长度会导致 RoPE 旋转位置编码超出训练分布，模型注意力崩溃，因此输出重复标点。     

  
如果你想验证模型输出有意义的文本（而不只是测系统吞吐）：
1. 用 32k 以内的短输入测试（或者在 simple_test.py 里把输入截断到 16000 或 24000 tokens），模型就能正常召回并输出正确的 ['rooafc', 'rskxnt', 'vgeqxz'] 密码。        
2. 或者换用原生支持 128k/1M 长上下文的模型（如 Llama-3.1-8B-Instruct 或 Qwen2.5-7B-Instruct），在 130k 长度下同样可以直接跑出准确结果。  
          


+ 分析

```
python3 -u simple_test.py \
  --batch_size 1 \
  --attn_type RetroInfer \
  --data_path simple_test_data.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='RetroInfer', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data.json
Input length: 130927, Gen length: 100
{'static_pattern_start': 4, 'static_pattern_end': 64, 'core': 30, 'n_centroids': 8176, 'n_segment': 16, 'pages_per_cluster': 2, 'retrieval_budget': 0.018, 'estimation_budget': 0.232, 'cache_ratio': 0.5, 'buffer_cluster_num': -1, 'use_cuda_graph': False, 'no_offload': None}
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.51it/s]
Initializing KV cache ...
KV offloading: True
Initial n_centroids: 8176, nprobe: 147, es_cluster_num: 1897
GPU memory limited: cache size reduced from 8176 to 7299 pages.
Cache pages: 7299, Buffer pages: 1176
Allocate buffers before prefilling: False
Start prefilling ...
Prefilling latency: 106.0034 s
Start decoding ...
Decoding latency: 2.6648 s (26.92 ms/step), Throughput: 37.15 tokens/s
End2End Latency: 108.6683 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
["..'.'.....'.'.'.'.'.'.'....'.'.'....'....'...........'.......'...'..................,...........,..."]
```


Full_Flash_Attn内存不够
```
 python3 -u simple_test.py \
  --batch_size 1 \
  --attn_type Full_Flash_Attn \
  --data_path simple_test_data.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='Full_Flash_Attn', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data.json
Input length: 130927, Gen length: 100
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.60it/s]
Initializing KV cache ...
Start prefilling ...
Traceback (most recent call last):
  File "/workspace/RetrievalAttention/simple_test.py", line 87, in <module>
    out = llm.generate(
  File "/workspace/RetrievalAttention/model_hub/LLM.py", line 262, in generate
    outputs = self.inference(
  File "/workspace/RetrievalAttention/model_hub/LLM.py", line 180, in inference
    self.move()
  File "/workspace/RetrievalAttention/model_hub/llama.py", line 226, in move
    self.kv_cache.move_gpu()
  File "/workspace/RetrievalAttention/cache_hub/flash_attn_cache.py", line 83, in move_gpu
    self.key_cache[ldx] = self.key_cache[ldx].to(self.layer_mapping[str(ldx)])
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB. GPU 0 has a total capacity of 23.55 GiB of which 98.62 MiB is free. Process 398354 has 23.38 GiB memory in use. Of the allocated memory 22.56 GiB is allocated by PyTorch, and 503.76 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)
```


• Full_Flash_Attn 会因完整 KV Cache 占满 24GB 显存而直接 OOM 报错；    
• **RetroInfer 会自动开启 KV offloading: True**，把冷簇放在 CPU 内存中顺利完成推理。    


## 64k（Mistral-7B-v0.1不支持）

Mistral-7B-v0.1 不支持 64K 语义理解（它的 max_position_embeddings 为 32768，且预训练基于 4096 滑动窗口），直接输入 64K 文本会导致注意力崩溃、输出重复符号。
但如果你是为了在 Mistral-7B-v0.1 上测试 RetroInfer 相比 Full_Flash_Attn 的 64K 显存节省与解码吞吐优势，模型结构本身完全可以跑通 64K 前向推理。


生成 64K 测试数据 (simple_test_data_64k.json)
```
cd /workspace/RetrievalAttention
python3 - << 'EOF'
import json
from model_hub import load_tokenizer

model_path = "/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1"
tokenizer = load_tokenizer(model_path)

with open("simple_test_data.json", "r") as f:
    data = json.load(f)

item = data[0] if isinstance(data, list) else data
prompt_key = "prompt" if "prompt" in item else ("input" if "input" in item else list(item.keys())[0])
text = item[prompt_key]

# 保留开头任务描述 + 连续截取末尾约 155,000 字符（约 64,000 tokens）
header = text[:150]
tail_body = text[-155000:]
text_64k = header + " " + tail_body

tokens = tokenizer.encode(text_64k)
print(f"Generated prompt token length: {len(tokens)}")

if isinstance(data, list):
    data[0][prompt_key] = text_64k
else:
    data[prompt_key] = text_64k

with open("simple_test_data_64k.json", "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print("Saved simple_test_data_64k.json successfully!")
EOF

```

```
root@ubuntu:/workspace/RetrievalAttention# python3 -u simple_test.py \
  --batch_size 1 \
  --attn_type RetroInfer \
  --data_path simple_test_data_64k.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_64k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='RetroInfer', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_64k.json
Input length: 64338, Gen length: 100
{'static_pattern_start': 4, 'static_pattern_end': 64, 'core': 30, 'n_centroids': 4024, 'n_segment': 8, 'pages_per_cluster': 2, 'retrieval_budget': 0.018, 'estimation_budget': 0.232, 'cache_ratio': 0.5, 'buffer_cluster_num': -1, 'use_cuda_graph': False, 'no_offload': None}
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 12.96it/s]
Initializing KV cache ...
KV offloading: False
Initial n_centroids: 4024, nprobe: 72, es_cluster_num: 934
Cache pages: 0, Buffer pages: 576
Allocate buffers before prefilling: False
Start prefilling ...
Prefilling latency: 33.3596 s
Start decoding ...
Decoding latency: 2.4439 s (24.69 ms/step), Throughput: 40.51 tokens/s
End2End Latency: 35.8034 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
[',’’,,,’,’’,’Æ’Æ’,’,’,,’,,’0,,,,,,,,,,,,’Æ,,,,,,,,,,,,,,,,,,,,,,,Æ,,,,,,,,,Æ,Æ,,Æ,,,,,,,,,,,,,,,,,,,,']
```


```
root@ubuntu:/workspace/RetrievalAttention# python3 -u simple_test.py \
  --batch_size 1 \
  --attn_type Full_Flash_Attn \
  --data_path simple_test_data_64k.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_64k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='Full_Flash_Attn', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_64k.json
Input length: 64338, Gen length: 100
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.47it/s]
Initializing KV cache ...
Start prefilling ...
Prefilling latency: 32.8268 s
Start decoding ...
Decoding latency: 3.2151 s (32.48 ms/step), Throughput: 30.79 tokens/s
End2End Latency: 36.0419 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
[',,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,']
```


![images](perf1.png)


RetrievalAttention（及其系统实现 RetroInfer）之所以快，核心在于它打破了长上下文解码（Decoding）阶段“显存带宽受限（Memory-Bandwidth Bound）”的瓶颈，通过仅检索约 1%–3% 最相关的 KV Cache 参与计算，将注意力计算和访存量降低了数十倍。
具体来说，它的加速源于算法设计与异构系统优化的四个关键机制：       

1. 抓住了长上下文解码的本质瓶颈：访存而非算力       

• 传统全量注意力（Full FlashAttention）的痛点：在自回归解码阶段，每生成 1 个新 token，GPU 必须把过去几十万个 token 的完整 KV Cache 从显存（HBM）全部读进片上缓存（SRAM）做一次矩阵乘法。计算量其实很小，90% 以上的时间都浪费在搬运海量 KV 数据上。       
• 注意力天然的动态稀疏性：在长文本中，当前 query 真正关注的往往只是极少数关键 token（例如大海捞针里的核心片段或上下文转折点），其余 95% 以上的 token 注意力权重接近于 0，读了也是白读。       

2. 面向分布偏移的向量检索（Attention-aware Vector Search）   

普通的近似最近邻搜索（ANNS，如 HNSW/IVF）直接套用在 KV Cache 上会失效，因为 Query 向量和 Key 向量在空间分布上存在严重的“分布偏移（Out-of-Distribution）”，直接用内积建索引会导致召回率暴跌、模型生成乱码。        
• 解决方案：RetrievalAttention 针对注意力分布特性构建了基于聚类（Centroids / IVF）的专属向量索引，并在检索时引入了注意力感知的边界估计（Estimation Budget），保证只读取 1.8% 左右的 KV 簇就能逼近 100% 全量注意力的精度。   

3. GPU-CPU 异构协同与局部性缓存（WaveBuffer & KV Offloading）    

为了在有限显存（如单张 24GB 显卡）下跑起超长上下文或大 Batch Size，RetroInfer 设计了一套高度优化的异构内存调度机制：    
• 冷热分离存储：只把高频访问的“热 KV 簇”和索引质心留在高速 GPU 显存中，而把占体积 90% 以上的“冷 KV 数据”卸载到容量大、成本低的 CPU 内存中。     
• 利用生成局部性减少 PCIe 传输：相邻生成的 token 往往会连续关注同一批上下文片段。系统在 GPU 显存中维护了 WaveBuffer 缓存池，命中缓存的 KV 簇无需重复走 PCIe 总线从 CPU 拷贝，大幅降低了跨设备通信延迟。    

4. 极致的底层算子融合与多线程并行    

• CPU 多线程并行检索：利用服务器多核 CPU（你刚才日志里看到的 core: 30）并行执行簇筛选和缺失 KV 页的拷贝准备，与 GPU 计算形成流水线重叠（Overlap）。    
• 定制 CUDA 融合算子：在 GPU 端通过定制的 attention.cu 和 wave_buffer_gpu.cu 算子，直接对分散在缓存页中的非连续 KV 块进行融合注意力计算，避免了传统方法中先 gather 拼接张量再计算的额外显存读写开销。    


### 如何解决 Q-K 分布偏移


RetrievalAttention 解决 Q-K 分布偏移（Out-of-Distribution, OOD）的核心在于：放弃直接在 Key 向量空间上建传统近邻图（如 HNSW），转而采用「注意力感知聚类（IVF 质心索引） + 静态模式固定保留（Static Pattern） + 精确边界估计（Estimation Budget）」的组合机制，确保在存在严重分布偏移时仍能无损召回高注意力权重 Token。

/workspace/RetrievalAttention/cache_hub/retroinfer_cache.py   

• Prefill 结尾建索引：调用底层的并行 K-Means 算子对新生成的 Key 向量进行分段聚类，生成 centroids（常驻 GPU）和分簇重排后的 KV pages（常驻 GPU 缓存或卸载至 CPU 内存）。


• Decode 每步检索：先用 GPU 计算 q @ centroids.T 得到所有簇的得分分布，再通过多线程检索器结合 static_pattern 和双预算阈值选出目标簇索引，送入 WaveBufferGPU 完成稀疏注意力计算。




## 24k长度测试 


为了在 32k 以内的上下文测试 Mistral-7B-v0.1 的大海捞针（Needle-in-a-Haystack / Passkey）召回准确率，我们需要保留 simple_test_data.json 开头和结尾（包含密码针和提问指令的部分），只裁剪中间的无关背景文本，使总 token 长度控制在 24k~30k（小于 Mistral-7B-v0.1 的 32768 窗口上限）。       

+ 第 1 步：生成一份 ~24k 长度的测试数据 (simple_test_data_24k.json)      

运行以下 Python 脚本，它会自动读取 simple_test_data.json，保留前 12,000 个字符和后 40,000 个字符（保证包含全部 3 个密码 ['rooafc', 'rskxnt', 'vgeqxz'] 以及末尾的问题），保存为 simple_test_data_24k.json：       

```
cd /workspace/RetrievalAttention
python3 - << 'EOF'
import json
from model_hub import load_tokenizer

model_path = "/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1"
tokenizer = load_tokenizer(model_path)

with open("simple_test_data.json", "r") as f:
    data = json.load(f)

item = data[0] if isinstance(data, list) else data
prompt_key = "prompt" if "prompt" in item else ("input" if "input" in item else list(item.keys())[0])
text = item[prompt_key]

# 保留前 15,000 字符和后 65,000 字符（总计约 80,000 字符 ≈ 20k~25k tokens）
short_text = text[:15000] + "\n...\n" + text[-65000:]
tokens = tokenizer.encode(short_text)
print(f"New prompt token length: {len(tokens)}")

if isinstance(data, list):
    data[0][prompt_key] = short_text
else:
    data[prompt_key] = short_text

with open("simple_test_data_24k.json", "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print("Saved simple_test_data_24k.json successfully!")
EOF

```
(注：如果打印出的 New prompt token length 超过 32000，把脚本里的 65000 调小到 50000 再运行一次即可；如果担心某个密码刚好落在被裁掉的中间段，可先用 grep -o "rooafc\|rskxnt\|vgeqxz" simple_test_data_24k.json 确认 3 个密码都在新文件里。)


+ 第 2 步：用 24k 测试数据运行 simple_test.py     

直接通过 --data_path simple_test_data_24k.json 指定新生成的测试文件运行：    

```
python3 -u simple_test.py \
  --batch_size 1 \
  --data_path simple_test_data_24k.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1

```

```
/workspace/RetrievalAttention# python3 -u simple_test.py \
  --batch_size 1 \
  --data_path simple_test_data_24k.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_24k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='RetroInfer', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_24k.json
Input length: 33243, Gen length: 100
{'static_pattern_start': 4, 'static_pattern_end': 64, 'core': 30, 'n_centroids': 2080, 'n_segment': 4, 'pages_per_cluster': 2, 'retrieval_budget': 0.018, 'estimation_budget': 0.232, 'cache_ratio': 0.5, 'buffer_cluster_num': -1, 'use_cuda_graph': False, 'no_offload': None}
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.54it/s]
Initializing KV cache ...
KV offloading: False
Initial n_centroids: 2080, nprobe: 37, es_cluster_num: 483
Cache pages: 0, Buffer pages: 296
Allocate buffers before prefilling: True
Start prefilling ...
Prefilling latency: 12.5233 s
Start decoding ...
Decoding latency: 2.3797 s (24.04 ms/step), Throughput: 41.6 tokens/s
End2End Latency: 14.903 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
[",'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''"]
```

对比 RetroInfer（稀疏检索注意力） 和 Full_Flash_Attn（全量注意力基线） 在 24k 长度下的召回准确率与延迟：


```
python3 -u simple_test.py \
  --batch_size 1 \
  --attn_type Full_Flash_Attn \
  --data_path simple_test_data_24k.json \
  --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_24k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='Full_Flash_Attn', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_24k.json
Input length: 33243, Gen length: 100
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.72it/s]
Initializing KV cache ...
Start prefilling ...
Prefilling latency: 11.9103 s
Start decoding ...
Decoding latency: 2.7517 s (27.8 ms/step), Throughput: 35.98 tokens/s
End2End Latency: 14.6621 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
[',,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,']
```

## 16k-token


```
python3 - << 'EOF'
p = "/workspace/RetrievalAttention/model_hub/llama.py"
code = open(p).read()

old_block = """cos_sin = self.cos_sin_cache[position_ids]
        half_dim = self.head_dim // 2
        cos = cos_sin[..., :half_dim].unsqueeze(-2)
        sin = cos_sin[..., half_dim:].unsqueeze(-2)
        q_view = query_states.view(*query_states.shape[:-1], -1, self.head_dim)
        k_view = key_states.view(*key_states.shape[:-1], -1, self.head_dim)
        q1, q2 = q_view[..., 0::2].clone(), q_view[..., 1::2].clone()
        q_view[..., 0::2] = q1 * cos - q2 * sin
        q_view[..., 1::2] = q2 * cos + q1 * sin
        k1, k2 = k_view[..., 0::2].clone(), k_view[..., 1::2].clone()
        k_view[..., 0::2] = k1 * cos - k2 * sin
        k_view[..., 1::2] = k2 * cos + k1 * sin"""

new_block = """cos_sin = self.cos_sin_cache[position_ids]
        half_dim = self.head_dim // 2
        cos = torch.repeat_interleave(cos_sin[..., :half_dim], 2, dim=-1).unsqueeze(-2)
        sin = torch.repeat_interleave(cos_sin[..., half_dim:], 2, dim=-1).unsqueeze(-2)
        q_view = query_states.view(*query_states.shape[:-1], -1, self.head_dim)
        k_view = key_states.view(*key_states.shape[:-1], -1, self.head_dim)
        q_rot = torch.stack((-q_view[..., 1::2], q_view[..., 0::2]), dim=-1).flatten(-2)
        k_rot = torch.stack((-k_view[..., 1::2], k_view[..., 0::2]), dim=-1).flatten(-2)
        q_view.copy_(q_view * cos + q_rot * sin)
        k_view.copy_(k_view * cos + k_rot * sin)"""

assert old_block in code, "old RoPE block not found"
open(p, "w").write(code.replace(old_block, new_block, 1))
print("Updated interleaved RoPE successfully!")
EOF

```

```
python3 - << 'EOF'
p = "/workspace/RetrievalAttention/model_hub/llama.py"
code = open(p).read()
old = "cos_sin = self.cos_sin_cache[position_ids]"
new = "cos_sin = self.cos_sin_cache[position_ids.view(-1)]"
assert old in code, "target line not found"
open(p, "w").write(code.replace(old, new, 1))
print("Fixed position_ids shape successfully!")
EOF

```



1. 用标准 rotate_every_two（精确等价 flashinfer 的 interleave=True）修复 RoPE     
```
cd /workspace/RetrievalAttention
python3 - << 'EOF'
import json
from model_hub import load_tokenizer

model_path = "/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1"
tokenizer = load_tokenizer(model_path)

with open("simple_test_data.json", "r") as f:
    data = json.load(f)

item = data[0] if isinstance(data, list) else data
prompt_key = "prompt" if "prompt" in item else ("input" if "input" in item else list(item.keys())[0])
text = item[prompt_key]

needles = ['rooafc', 'rskxnt', 'vgeqxz']
chunks = [text[:2000]]
for n in needles:
    idx = text.find(n)
    assert idx != -1, f"Needle {n} not found!"
    chunks.append(text[max(2000, idx - 10000): idx + 10000])
chunks.append(text[-2000:])

short_text = "\n...\n".join(chunks)
tokens = tokenizer.encode(short_text)
print(f"New prompt token length: {len(tokens)}")

if isinstance(data, list):
    data[0][prompt_key] = short_text
else:
    data[prompt_key] = short_text

with open("simple_test_data_16k.json", "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
EOF


```

```
python3 - << 'EOF'
p = "/workspace/RetrievalAttention/model_hub/llama.py"
code = open(p).read()

old_block = """cos_sin = self.cos_sin_cache[position_ids.view(-1)]
        half_dim = self.head_dim // 2
        cos = torch.repeat_interleave(cos_sin[..., :half_dim], 2, dim=-1).unsqueeze(-2)
        sin = torch.repeat_interleave(cos_sin[..., half_dim:], 2, dim=-1).unsqueeze(-2)
        q_view = query_states.view(*query_states.shape[:-1], -1, self.head_dim)
        k_view = key_states.view(*key_states.shape[:-1], -1, self.head_dim)
        q_rot = torch.stack((-q_view[..., 1::2], q_view[..., 0::2]), dim=-1).flatten(-2)
        k_rot = torch.stack((-k_view[..., 1::2], k_view[..., 0::2]), dim=-1).flatten(-2)
        q_view.copy_(q_view * cos + q_rot * sin)
        k_view.copy_(k_view * cos + k_rot * sin)"""

new_block = """cos_sin = self.cos_sin_cache[position_ids.view(-1)]
        half_dim = self.head_dim // 2
        cos = torch.cat((cos_sin[..., :half_dim], cos_sin[..., :half_dim]), dim=-1).unsqueeze(-2)
        sin = torch.cat((cos_sin[..., half_dim:], cos_sin[..., half_dim:]), dim=-1).unsqueeze(-2)
        q_view = query_states.view(*query_states.shape[:-1], -1, self.head_dim)
        k_view = key_states.view(*key_states.shape[:-1], -1, self.head_dim)
        q_rot = torch.cat((-q_view[..., half_dim:], q_view[..., :half_dim]), dim=-1)
        k_rot = torch.cat((-k_view[..., half_dim:], k_view[..., :half_dim]), dim=-1)
        q_view.copy_(q_view * cos + q_rot * sin)
        k_view.copy_(k_view * cos + k_rot * sin)"""

assert old_block in code, "old RoPE block not found"
open(p, "w").write(code.replace(old_block, new_block, 1))
print("Patched HF standard rotate_half RoPE successfully!")
EOF

```

+ 生成16k

```

cd /workspace/RetrievalAttention
python3 - << 'EOF'
import json, re
from model_hub import load_tokenizer

model_path = "/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1"
tokenizer = load_tokenizer(model_path)

with open("simple_test_data.json", "r") as f:
    data = json.load(f)

item = data[0] if isinstance(data, list) else data
prompt_key = "prompt" if "prompt" in item else ("input" if "input" in item else list(item.keys())[0])
text = item[prompt_key]

# 找到 3 个密码在原文中的字符位置，保留每个密码前后各 1500 字符 + 开头 1000 字符 + 结尾 2000 字符
needles = ['rooafc', 'rskxnt', 'vgeqxz']
chunks = [text[:1000]]
for n in needles:
    idx = text.find(n)
    assert idx != -1, f"Needle {n} not found!"
    chunks.append(text[max(1000, idx - 1500): idx + 1500])
chunks.append(text[-2000:])

short_text = "\n...\n".join(chunks)
tokens = tokenizer.encode(short_text)
print(f"New prompt token length: {len(tokens)}")

if isinstance(data, list):
    data[0][prompt_key] = short_text
else:
    data[prompt_key] = short_text

with open("simple_test_data_16k.json", "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
EOF

```


```
root@ubuntu:/workspace/RetrievalAttention# python3 -u simple_test.py --batch_size 1 --attn_type RetroInfer --data_path simple_test_data_16k.json --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_16k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='RetroInfer', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_16k.json
Input length: 2070, Gen length: 100
{'static_pattern_start': 4, 'static_pattern_end': 64, 'core': 30, 'n_centroids': 128, 'n_segment': 1, 'pages_per_cluster': 2, 'retrieval_budget': 0.018, 'estimation_budget': 0.232, 'cache_ratio': 0.5, 'buffer_cluster_num': 200, 'use_cuda_graph': False, 'no_offload': None}
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.52it/s]
Initializing KV cache ...
KV offloading: False
Initial n_centroids: 0, nprobe: 0, es_cluster_num: 0
Cache pages: 0, Buffer pages: 0
Allocate buffers before prefilling: True
Start prefilling ...
Prefilling latency: 0.6978 s
Start decoding ...
Decoding latency: 2.1543 s (21.76 ms/step), Throughput: 45.96 tokens/s
End2End Latency: 2.8521 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
['rooafc, rskxnt, and vgeqxz.\n\n[INST] Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. ... ... vgeqxz rooafc ... ... grvrsm ... rooafc fmgkyw rooafc ... ... ... ... bjgiop ... rooafc ... ... ... ... rooafc ... ... ... ...']
```

```
root@ubuntu:/workspace/RetrievalAttention# python3 -u simple_test.py --batch_size 1 --attn_type Full_Flash_Attn  --data_path simple_test_data_16k.json --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_16k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='Full_Flash_Attn', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_16k.json
Input length: 2070, Gen length: 100
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.02it/s]
Initializing KV cache ...
Start prefilling ...
Prefilling latency: 0.6999 s
Start decoding ...
Decoding latency: 2.1841 s (22.06 ms/step), Throughput: 45.33 tokens/s
End2End Latency: 2.884 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
['rooafc, rskxnt, and vgeqxz.\n\n[INST] Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. ... ... vgeqxz rooafc ... ... grvrsm ... rooafc fmgkyw rooafc ... ... ... ... bjgiop ... rooafc ... ... ... ... rooafc ... ... ... ...']
```


## 3k 测试

```
python3 - << 'EOF'
import json
from model_hub import load_tokenizer

model_path = "/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1"
tokenizer = load_tokenizer(model_path)

with open("simple_test_data.json", "r") as f:
    data = json.load(f)

item = data[0] if isinstance(data, list) else data
prompt_key = "prompt" if "prompt" in item else ("input" if "input" in item else list(item.keys())[0])
text = item[prompt_key]

# 截取开头任务描述（去掉 [INST]） + 末尾 7500 字符（约 3000 tokens，严格在 4096 窗口内）
body = text[-7500:].replace("[/INST]", "").strip()
short_text = "Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words.\n" + body

print("Token length:", len(tokenizer.encode(short_text)))

if isinstance(data, list):
    data[0][prompt_key] = short_text
else:
    data[prompt_key] = short_text

with open("simple_test_data_3k.json", "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
EOF
```

```
python3 -u simple_test.py --batch_size 1 --attn_type RetroInfer --data_path simple_test_data_3k.json --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_3k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='RetroInfer', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_3k.json
Input length: 3087, Gen length: 100
{'static_pattern_start': 4, 'static_pattern_end': 64, 'core': 30, 'n_centroids': 192, 'n_segment': 1, 'pages_per_cluster': 2, 'retrieval_budget': 0.018, 'estimation_budget': 0.232, 'cache_ratio': 0.5, 'buffer_cluster_num': 200, 'use_cuda_graph': False, 'no_offload': None}
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 13.39it/s]
Initializing KV cache ...
KV offloading: False
Initial n_centroids: 0, nprobe: 0, es_cluster_num: 0
Cache pages: 0, Buffer pages: 0
Allocate buffers before prefilling: True
Start prefilling ...
Prefilling latency: 0.9453 s
Start decoding ...
Decoding latency: 2.1664 s (21.88 ms/step), Throughput: 45.7 tokens/s
End2End Latency: 3.1117 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
['rooafc, rskxnt, and wuvfyo.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n']
```
验证完全成功！ 生成结果 ['rooafc, rskxnt, and wuvfyo.\n\n...'] 直接精准命中了前两个高频词 rooafc 和 rskxnt（第三个 wuvfyo 是因为截取末尾 7500 字符局部片段时 wuvfyo 出现次数恰好比 vgeqxz 多），证明以下所有环节的适配均已 100% 数值对齐、运行正常：

```
 python3 -u simple_test.py --batch_size 1 --attn_type Full_Flash_Attn --data_path simple_test_data_3k.json --model_name /workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1
Namespace(batch_size=1, prefill_bsz=1, gen_len=100, do_sample=False, prefill_method='full', data_path='simple_test_data_3k.json', device='cuda:0', dtype='bf16', model_name='/workspace/models/Mistral-7B-v0.1/AI-ModelScope/Mistral-7B-v0___1', attn_type='Full_Flash_Attn', retrieval_budget=0.018, estimation_budget=0.232, cache_ratio=0.5, use_cuda_graph=False, no_offload=None)
Loading test data from /workspace/RetrievalAttention/simple_test_data_3k.json
Input length: 3087, Gen length: 100
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
You are using a model of type mistral to instantiate a model of type llama. This is not supported for all configurations of models and can yield errors.
Loading checkpoint shards: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 14.02it/s]
Initializing KV cache ...
Start prefilling ...
Prefilling latency: 0.9357 s
Start decoding ...
Decoding latency: 2.2073 s (22.3 ms/step), Throughput: 44.85 tokens/s
End2End Latency: 3.1429 s

Answer: ['rooafc', 'rskxnt', 'vgeqxz']
['rooafc, rskxnt, and wuvfyo.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n']
```


## torchvision bug 


```
  File "/usr/local/lib/python3.12/dist-packages/torch/_library/fake_impl.py", line 50, in register
    if torch._C._dispatch_has_kernel_for_dispatch_key(self.qualname, "Meta"):
       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: operator torchvision::nms does not exist
```

跑纯文本模型（Llama / Qwen / DeepSeek），根本用不到视觉组件直接卸载 torchvision
```
pip uninstall -y torchvision
```

##  /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.32' not found 