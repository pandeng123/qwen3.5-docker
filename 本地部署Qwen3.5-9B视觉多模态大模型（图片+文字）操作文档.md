# 本地部署Qwen3.5-9B视觉多模态大模型（图片+文字）操作文档

## 一、模型基础信息

官方介绍：[https://modelscope.cn/models/Qwen/Qwen3.5-](https://modelscope.cn/models/Qwen/Qwen3.5-9B/summary)[9](https://modelscope.cn/models/Qwen/Qwen3.5-9B/summary)[B/summary](https://modelscope.cn/models/Qwen/Qwen3.5-9B/summary)

## 二、本地硬件配置及影响

|硬件|关键参数|对模型部署的影响|
|---|---|---|
|CPU|14 vCPU Intel(R) Xeon(R) Gold 6330 CPU @ 2.00GHz|多核高算力，支持 CPU 推理兜底，应对模型部署、推理无压力|
|GPU|RTX 3090(24GB) * 1，搭配 CUDA 12.4|24GB 大显存，支持 CUDA 12.4 加速，可满足高并发、大上下文推理需求，无显存瓶颈|
|内存|90GB|内存充足，可给 GPU/模型分配足量内存，避免推理时内存不足，保障运行流畅|
|硬盘|系统盘:30 GB；数据盘:免费:50GB SSD、付费:0GB|50GB 免费 SSD 数据盘可满足模型存储需求，加载速度快，无存储瓶颈|
|镜像|PyTorch 2.5.1、Python 3.12(ubuntu22.04)、CUDA 12.4|适配模型部署环境，支持 CUDA 加速，可直接用于模型推理、框架部署|
## 三、显存与上下文长度计算

### 基础固定参数

- 参数量：**9B = 9×10⁹**
- 层数总 Transformer 块：**32 层**
- 隐藏维度：**4096**
- 头维度通用：**128 / 256**
- FFN 中间维度：**12288**
- 上下文长度：**262144 (262k)** / 最大 **1010000 (1M)**
- 精度默认：**FP16 = 2 字节**

### 1. 模型权重显存（纯模型大小）

公式：

![img](https://cdn.nlark.com/yuque/__latex/f442b2e72a2dee70dff09502d395c0e1.svg)

- 示例（9B + FP16）：![img](https://cdn.nlark.com/yuque/__latex/23c6637bbb1420f4361604d01c6c0b39.svg)
- 示例（9B + INT8）：![img](https://cdn.nlark.com/yuque/__latex/2d8f1c41bf4e6089ffc664fae1ab1bff.svg)

### 2. 模型部署显存（加载模型）

公式：

![img](https://cdn.nlark.com/yuque/__latex/27d71e6ef5a212e5fcff840bf8566bbf.svg)

- 示例（FP16）：![img](https://cdn.nlark.com/yuque/__latex/91aff897de1586cf2a0a60a75e4be110.svg)
- 示例（INT8）：![img](https://cdn.nlark.com/yuque/__latex/5da1f459d6fc6bd53be71ed4f06cad13.svg)

### 3. KV Cache 上下文显存（核心）

公式（标准大模型通用）：

![img](https://cdn.nlark.com/yuque/__latex/8aac64069cff53838b61c904476a5856.svg)

（L=32层、H=4096、S=上下文长度、2=K+V、FP16字节数=2）

- 示例 1（原生上下文 S=262144）：![img](https://cdn.nlark.com/yuque/__latex/59dfe376756878a82fec1d35abd05d53.svg)
- 示例 2（最大扩展 S=1,010,000）：![img](https://cdn.nlark.com/yuque/__latex/8f60eeeb363e2d7117491e797e83e251.svg)

说明：该模型支持超长上下文（262k～1M），KV Cache 占用显存规模较大属于正常现象。

### 4. 推理总显存

公式：

![img](https://cdn.nlark.com/yuque/__latex/4588b3c7c50dfda99b89364be45ea719.svg)

- 示例 1（FP16 + 262k 上下文）：![img](https://cdn.nlark.com/yuque/__latex/b39ffef6828844586a5c4ddff003b9de.svg)
- 示例 2（FP16 + 1M 上下文）：![img](https://cdn.nlark.com/yuque/__latex/2e9f7f8286f819a5363c7f7f332daf17.svg)
- 示例 3（INT8 + 262k 上下文）：KV按INT8算减半为80GB，推理显存![img](https://cdn.nlark.com/yuque/__latex/ff8d7a4ee9349ac8e15fd7099856c5e9.svg)

### 5. 单 Token 显存增长

公式：

![img](https://cdn.nlark.com/yuque/__latex/aa0ca0d0897e068498d7a23c6d8dbe5c.svg)

- 示例（FP16）：![img](https://cdn.nlark.com/yuque/__latex/dce1c97e89ae69626fa3cf1fab18526f.svg)

### 极简总结

| 维度            | 数值     |
| --------------- | -------- |
| FP16 权重       | 16.76 GB |
| FP16 部署       | 20.11 GB |
| 262k 上下文 KV  | 160 GB   |
| 262k 推理总显存 | ≈ 180 GB |
| 1M 上下文推理   | ≈ 632 GB |
| INT8 262k 推理  | ≈ 90 GB  |

## 四、模型下载

```Plain Text
pip install modelscope  # 安装ModelScope
modelscope download --model Qwen/Qwen3.5-9B  # 下载完整模型库

#SDK下载方式
#模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen3.5-9B')
```

## 五、部署框架选择（vLLM vs Ollama）

### 1. 框架对比

|维度|vLLM|Ollama|
|---|---|---|
|使用门槛|高（需 Python、CUDA、代码集成）|极低（单命令 `ollama run`）|
|性能/并发|极高（100 + 并发、高吞吐）|低（单用户/轻量，<10 并发）|
|吞吐量|7B 模型：~200–300 token/s（A100/4090）|7B 模型：~40–60 token/s（同硬件）|
|硬件支持|主力 NVIDIA CUDA；多 GPU/多机集群|全平台：macOS/Windows/Linux/CPU/GPU|
|模型格式|Hugging Face（FP16/BF16/INT4/8）|主打 GGUF（4/8-bit 量化）|
|分布式|原生支持多机张量并行|不支持|
|冷启动|慢（加载大模型、初始化引擎）|快（预量化、轻量加载）|
|适用场景|生产 API、高并发服务、批量推理|个人测试、原型、离线本地、轻量应用|
### 2. 框架特点总结

- Ollama：优点是跨平台、一键部署、全显卡兼容、上手极快；缺点是无PagedAttention、无连续批处理、并发弱、速度上限低。

- vLLM：优点是带PagedAttention+FlashAttention、高吞吐高并发、适合生产服务；缺点是仅支持NVIDIA+Linux、配置复杂、不适合普通个人快速体验。

### 3. 本地部署限制

本地硬件为 14 vCPU Intel(R) Xeon(R) Gold 6330 + RTX 3090（24GB）GPU，搭配 CUDA 12.4，适配 vLLM 部署要求，可正常通过 vLLM 进行本地部署，满足高并发推理需求。

## 六、Qwen3.5-9B 量化模型推荐

|模型名称|量化格式|核心技术|推荐场景|显存/速度特点|
|---|---|---|---|---|
|unsloth/Qwen3.5-9B-GGUF|GGUF|llama.cpp 主流 k-quants|CPU/边缘部署、Mac|省显存，速度适中，适配9B模型推理|
|cyankiw/Qwen3.5-9B-AWQ-4bit|AWQ (Safetensors)|激活感知权重量化|GPU 高性能推理|速度快，精度损失极小，适配RTX 3090|
|diodel/Qwen3.5-9B-Q4_K_M-GGUF|GGUF (Q4_K_M)|llama.cpp 高精度量化|兼顾显存与质量|比基础 GGUF 更稳，适配9B模型长上下文推理|
### 七、vLLM 自带api

1. **✅ 自带 API 服务器（必须有）**
   - 执行 `vllm serve` 命令时，vLLM 会自动启动一个 **FastAPI 底层**的 HTTP 服务器vLLM。
   - 提供 **100% 兼容 OpenAI** 的接口：
     - `/v1/chat/completions`（对话，Dify 最常用）
     - `/v1/completions`（补全）
     - `/v1/models`（模型列表）
     - 支持 **流式输出 SSE**、**函数调用**vLLM

##### 把 vLLM 源换成国内镜像，这样下载速度更快。

vLLM 官方 nightly 源在国内很慢，可以换成 **阿里云 PyPI 或清华源**（已同步 vLLM）：

```
# 方案A：用阿里云（更稳）
uv pip install vllm \
  --torch-backend=auto \
  --index-url https://mirrors.aliyun.com/pypi/simple/

# 方案B：用清华源
uv pip install vllm \
  --torch-backend=auto \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple/
```

VLLM启动命令

```
vllm serve /root/autodl-tmp/models/Qwen/Qwen3___5-4B \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --reasoning-parser qwen3  
  
vllm serve /root/autodl-tmp/qwen3.5-9B \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --reasoning-parser qwen3 \
```

4B-16bit-3090-32K上下文-部署显存12G

9B-16bit-3090-32K上下文-部署显存爆炸

9B-16bit-3090-4K上下文-部署显存20G



映射到外网服务器

ssh -L 8000:localhost:8000 root@connect.nmb2.seetacloud.com -p 20251



访问外网部署模型

pandeng@pandeng-virtual-machine:~$ curl --noproxy "*" -v http://localhost:8000/health
*   Trying 127.0.0.1:8000...
* Connected to localhost (127.0.0.1) port 8000 (#0)
> GET /health HTTP/1.1
> Host: localhost:8000
> User-Agent: curl/7.81.0
> Accept: */*
* Mark bundle as not supporting multiuse
< HTTP/1.1 200 OK
< date: Tue, 07 Apr 2026 10:38:23 GMT
< server: uvicorn
< content-length: 0
< 
* Connection #0 to host localhost left intact