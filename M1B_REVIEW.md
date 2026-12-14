# Phase 1B implementation and review

本次基于 origin/main 的 fcbfc26f08d6259bb4302f239e1fdf54796af863。工作分支为 feat/phase-1b-minicpm5。

## 当前完成范围

- 冻结官方样本拓扑，按 Embedding、LM Head、Attention、Dense、Shared、Routed、Router、Norm 分组核对参数。总参数 15,002,552,320，单 token 激活参数 2,504,574,976。
- 混合量化权重体积核对通过。静态权重 7,748,997,120 B，B=1 激活权重 1,304,727,552 B。
- 实现理论 Coupon-Collector、集中支持集倾斜边界、代表性打包直方图与 64 行硬件填充计数。期望命中专家数和代表性直方图各自保留语义说明。
- 实现逐步 Decode 的上下文增长、权重/KV/Embedding/logits DDR 流量、三个层次的 DDR 字节对账、4-Slice 序列分区与部分输出/LSE 归约搬运下界。
- 提供 minicpm5 CLI，输出主切片与 B=16、alpha=1/2/3.5 冒烟切片、离线 HTML、JSON 和内容哈希。裁决明确为 PARTIAL。

## 系统性 review 结果

### P1 完整 M1b 预测路径仍待实现

当前交付包含解析下界与参数盘点，完整算子 DAG、三级全链路流量与独立容量预算、L1 超容降级、七位融合开关及对照预测、算子级时序轨道尚未接通既有生产状态机与 Gate 1–4。新增输出采用独立 inventory 文件格式，后续需要接入正式四大 IR schema 及 RunManifest。验收状态为未通过。

### P1 Tier 0 对齐仍待实现

本地 ArchEva 提交为 4fa6a2549d7290ad99559b5a607500f2adbdc19b，运行 audit/run_checks.sh 返回 ALL PASS (257/257 checks)。文档指定 ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b 对象在该仓库中缺失。固定 16 算子消融、四象限 OracleDiffReport 与残差门槛仍待实现。指定版本验收状态为未验证。

### P2 文档近似值与精确离散口径存在差异

- Prefill 精确因果三角 S(S+1) 得到 1,035.796416 ms，文档使用 S² 近似得到约 1,035.68 ms。
- Decode 128 步包含 L0+1 至 L0+128，计入 KV 写回、Embedding 单行读取与 logits 外部输出，累计下界为 1,424.308256 ms。文档列值为 1,423.99 ms。
- B=16、context=4097 的 DDR 下界为 64.037928 ms，文档约值为 64.00 ms。

保留精确计数，后续验收需要按相同工作量口径比较。

### P2 倾斜边界采用显式工程假设

alpha 表示支持专家集收缩到 ceil(160/alpha)，最小 16。真实路由直方图与 alpha 的映射需要独立样本校准。所有结果标记 extrapolated。当前静态 64 行 Padding 计数仅用于保守计数检查，完整 Ragged Grouped GEMM 预测仍待实现。

## 验证

- 原有 55 项 unittest 通过。
- 新增 5 项 regression 测试通过，覆盖参数/体积、路由守恒、逐步流量、输入边界、交付字节确定性。
- ruff check src tests 通过。
- 本地 ArchEva 257/257 检查通过，其 SHA 与方案锁定值有差异。

## Review 修复记录

- Decode 初始上下文拒绝布尔值、浮点数和 NaN，避免无效输入进入逐步累计。
- 解析盘点输出使用 workload_inventory.json、hardware_inventory.json、mapping_inventory.json、analytical_inventory.json 和 inventory_manifest.json。正式四大 IR 交付仍待完成。
- 新增可选线性子集诊断，经已有类型化 IR、状态机、容量校验和 Gate 1–4 执行。每个算子的参数量严格对应自身矩阵，子集参数守恒独立于全模型参数盘点。
- 诊断采用 B=1、S=1 的确定性整数路由，两次执行分别打开和关闭 QKV 合并。该选择用于控制诊断产物规模，结果记录实际工况。七位融合和主工况验收仍待完成。
- 可选参考版本检查在 SHA 不匹配、工作区存在已跟踪修改、Git 失败、目录缺失或执行超时时返回 BLOCKED。在固定版本上才执行 257 项基线检查，16 算子对齐结果始终保留未通过状态。
- 已实际运行带线性诊断及参考校验的 minicpm5 入口，顶层裁决为 PARTIAL。
- 本轮未实现 M2 DES、全量扫描或 Ragged 优化。上述 P1 缺口仍未关闭，M1b 整体验收仍未通过。

## 重放

```bash
PYTHONPATH=src python3 -m perf_agent minicpm5 --out-dir ./runs/m1b-inventory
PYTHONPATH=src python3 -m perf_agent minicpm5 --out-dir ./runs/m1b-diagnostics --linear-diagnostics --reference-dir /path/to/arch_model
PYTHONPATH=src python3 -m unittest discover -s tests -q
ruff check src tests
```
