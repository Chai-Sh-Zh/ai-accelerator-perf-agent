# M3 服务模拟与模型摄入

## 已实现的路径

主 CLI 已提供以下两条路径。

- `serve` 读取冻结到达轨迹、调度策略、KV 容量、固定前缀和逐批形状对应的执行时长。模拟器在每个批次结束后重新准入请求，记录排队、首 token、完成时刻和逐请求平均 TPOT。使用 nearest-rank 输出 P50、P95、P99。
- `ingest-model` 读取本地 HF 配置与 Safetensors 头部，或经过校验与形状推导的自包含 ONNX DAG。支持的图可生成 Workload IR，再调用现有硬件适配、自动重切分、Gate 1–4 和标准交付流程。

服务报告包含 `serving_result.json`、`serving_scenario.json`、`summary.md`、`analysis.html`、`evidence_manifest.json` 与产物 SHA-256 清单。HTML 完全离线，可筛选单个请求的批次并展开 query、past 和 KV 占用。显示的汇总指标由确定性代码生成，绑定到场景哈希与 evidence ID。

## 服务场景约定

固定策略为 `fifo_prefill_first`。每次执行完整 prefill 或 decode 批次，新请求在批次边界准入。FIFO 队首受 KV 容量阻塞时，后续请求等待。准入时预留该请求后续所需的全部私有 KV，完成后释放。固定前缀只计入一次物理容量，贯穿整个场景。

Prefill 产生首个输出 token。`decode_steps` 表示之后执行的 forward 次数，因此输出 token 数为 `1 + decode_steps`。输入必须提供每个实际批次的 query/past 形状与执行时长，缺少时长会明确失败。到达时间相同的请求保留输入顺序。

百分位只描述给定有限轨迹。全部节点标为 `extrapolated`，场景携带 `SCENARIO_ASSUMED` 水印。当前未对随机到达分布进行采样，也未导入生产调度器或独立硬件时序数据。

## 模型摄入边界

| 输入 | 元数据能力 | 可预测子集 |
| --- | --- | --- |
| HF + Safetensors | 配置哈希、分片索引一致性、张量 dtype/shape/offset、总元素量、头部哈希，可调用可信 `hf_inspect.py` 离线交叉校验 | 显式选择的单个二维 F16/BF16 线性权重，输入为 A16，偏置排除 |
| ONNX | 文件哈希、官方 checker、形状推导、符号维数、图边、初始化器、opset | 静态二维或三维 A16 激活与二维 W16 初始化器的标准 MatMul DAG，中间边显式 DDR 物化 |

ONNX 摄入拒绝外置权重、嵌套子图和稀疏初始化器。降低为 Workload IR 时也会拒绝动态形状、非 MatMul 节点、共享初始化器和未计入的参数，避免忽略部分图后输出完整预测。HF 路径只读取权重元数据，不执行模型目录中的自定义 Python 代码。元数据哈希不覆盖 Safetensors 权重 payload。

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

## 本次验证

- 13 项定向测试通过，包含主 CLI 路由、五次独立进程重放、哈希一致、KV 队首阻塞、前缀共享、P95/P99、HTML 转义和非法模型处理。
- 对合成 BF16 Safetensors 分片调用现有 ArchEva `hf_inspect.py` 交叉核对成功，再经正式 CLI 得到四门禁通过的预测包。
- 在禁网 headless Chromium 中验证报告加载、请求筛选与批次展开。浏览器验证未增加产品运行时依赖。
- 样例为合成数据。本次验证证明功能正确性与可复现性，硬件预测精度仍需独立 RTL 或硅后 trace 验收。
