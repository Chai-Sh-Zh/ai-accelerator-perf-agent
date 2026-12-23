# M3 服务模拟与模型摄入

## 已实现的路径

主 CLI 已提供以下两条路径。

- `serve` 读取冻结到达轨迹或固定 seed 的采样配置、调度策略、KV 容量、前缀缓存，以及逐批时长表或显式解析成本系数。模拟器在每个批次结束后重新准入请求，记录排队、首 token、完成时刻和逐请求平均 TPOT。使用 nearest-rank 输出 P50、P95、P99。
- `ingest-model` 读取本地 HF 配置与 Safetensors 头部，或经过校验与形状推导的自包含 ONNX DAG。支持显式选择的 HF 单投影或 gate/up/SwiGLU/down MLP，ONNX 支持 MatMul 与同形 Sigmoid/Add/Mul 点算子。支持的图可生成 Workload IR，再调用现有硬件适配、自动重切分、Gate 1–4 和标准交付流程。

服务报告包含 `serving_result.json`、`serving_scenario.json`、`summary.md`、`analysis.html`、`evidence_manifest.json` 与产物 SHA-256 清单。使用 `arrival_distribution` 时额外写出 `serving_trace.json`，其中包含展开后的可重放到达列表。HTML 完全离线，可筛选单个请求的批次并展开 query、past、row phase、队列深度和 KV 占用。

## 服务场景约定

支持 `fifo_prefill_first` 和 `decode_first_chunked`。前者执行同质的完整 prefill 或 decode 批次。后者在显式 batch size 和 token budget 内混合 decode 与分块 prefill。新请求在批次边界准入。FIFO 队首受 KV 容量阻塞时，后续请求等待。准入时预留私有 KV，完成后释放。固定前缀只计入一次物理容量。可复用前缀进入确定性 LRU 缓存，当前没有活跃用户时可被驱逐。

Prefill 产生首个输出 token。`decode_steps` 表示之后执行的 forward 次数，因此输出 token 数为 `1 + decode_steps`。到达可以是冻结列表，也可以用 `arrival_distribution` 根据固定 seed 从经验间隔和请求模板采样。服务时间可用逐批形状时长表或 `service_costs` 解析成本指定。成本系数属于分析情景，不代表实测硬件时序。相同到达时间保留输入顺序。

百分位只描述给定有限轨迹。全部节点标为 `extrapolated`，场景携带 `SCENARIO_ASSUMED` 水印。固定 seed 采样支持可复现的情景研究，尚未代表生产到达分布、生产调度器或独立硬件时序。

## 模型摄入边界

| 输入 | 元数据能力 | 可预测子集 |
| --- | --- | --- |
| HF + Safetensors | 配置哈希、分片索引一致性、张量 dtype/shape/offset、总元素量、头部哈希，可调用可信 `hf_inspect.py` 离线交叉校验 | 显式选择的单个二维 F16/BF16 线性权重，或 gate/up/SwiGLU/down MLP block。偏置排除。 |
| ONNX | 文件哈希、官方 checker、形状推导、符号维数、图边、初始化器、opset | W16A16 rank-2 MatMul，以及共享 `[K,N]` 权重的 rank-3 `[B,S,K]` MatMul。支持同形 Sigmoid/Mul/Add 链，和 rank-3 的通道 bias Add，bias 形状为 `[N]`、`[1,N]` 或 `[1,1,N]`。符号维度须显式绑定正整数。 |

ONNX 摄入拒绝外置权重、嵌套子图和稀疏初始化器。Rank-3 token 数按 `B*S` 展开到 Workload IR 的矩阵与向量算子。Bias 元素计入参数总量和 Add 的权重流量。Lowering 会拒绝未绑定维度、不支持算子、非通道 bias 广播、共享 initializer 的多次消费、未消费输入或未计入的初始化器，避免忽略部分图后输出完整预测。HF 路径只读取权重元数据，不执行模型目录中的自定义 Python 代码。元数据哈希不覆盖 Safetensors 权重 payload。

任意 Transformer、MoE 或带任意算子 ONNX 的通用端到端预测，仍需要扩展 lowering 与对应内核模型。专用 MiniCPM5 路径继续使用现有确定性适配器。

## 命令示例

```bash
perf-agent serve \
  --input examples/serving_scenario.json \
  --out-dir runs/serving-example

perf-agent ingest-model \
  --format hf --input /path/to/local-snapshot \
  --hf-inspect /path/to/trusted/hf_inspect.py \
  --lower --weight model.layers.0.self_attn.q_proj.weight \
  --tokens 16 --predict --out-dir runs/hf-projection

perf-agent ingest-model \
  --format onnx --input /path/to/static-matmul.onnx \
  --lower --predict --out-dir runs/onnx-matmul

python -m pytest -q tests/test_serving_level2.py tests/test_model_ingest.py
```

## 独立进程重放

支持的 HF 与 ONNX 预测包可通过 `python -m perf_agent.replay --manifest ... --report ... --runs 5 --model-input ...` 重放。输入必须匹配原始记录的哈希。每次使用独立进程、临时输出和内容存储，源 RunManifest 内容保持不变。HF 核对配置和 Safetensors 头部哈希，ONNX 核对完整文件哈希。HF 权重 payload 不在元数据哈希范围内。重放不会执行外部 `--hf-inspect` 脚本。

## 本次验证

- 模型摄入与服务共 25 项定向测试纳入回归，包含主 CLI 路由、五次独立进程重放、哈希一致、KV 队首阻塞、经验采样与 trace 重放、混合 token budget、前缀共享、P95/P99、HTML 转义、HF SwiGLU、ONNX 符号维度绑定、批量矩阵乘、通道偏置和非法模型处理。
- 对合成 BF16 Safetensors 分片调用现有 ArchEva `hf_inspect.py` 交叉核对成功，再经正式 CLI 得到四门禁通过的预测包。
- 在禁网 headless Chromium 中验证报告加载、请求筛选与批次展开。浏览器验证未增加产品运行时依赖。
- 样例为合成数据。本次验证证明功能正确性与可复现性，硬件预测精度仍需独立 RTL 或硅后 trace 验收。
- `examples/serving_distribution.json` 使用合成到达与服务成本，只用于说明可复现输入格式。
