
# run 
```
sudo docker run -it --rm --net=host    --gpus=all     -e UID=root    --ipc host --shm-size="32g" --privileged   -u 0 -d  -p 8000:7000 -v /pytorch/models/:/models -v /pytorch:/workspace --shm-size=4g  --name  retrieve   --entrypoint "/bin/bash"  nvcr.io/nvidia/pytorch:24.07-py3 
```

 

requirements.txt注释vllm==0.14.1+cu130
```
torch==2.9.1+cu130
#vllm==0.14.1+cu130
```


```
python3 -m pip install -r requirements.txt
```

```
python3 -m pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```


```
python3 -u simple_test.py --batch_size 1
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