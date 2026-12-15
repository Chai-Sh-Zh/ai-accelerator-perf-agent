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
- Decode 的 context 表示 Attention 总长度，历史 KV 读取 context-1，新 KV 写入一次。修复双计后，128 步完整外部 DDR 下界为 1,424.279584 ms。方案核心口径仅计权重和历史 KV 读，约为 1,423.99 ms。此前 1,424.308256 ms 包含双计错误。
- B=16、context=4097 的 DDR 下界已相应移除当前 token 的重复读取。

保留精确计数，后续验收需要按相同工作量口径比较。

### P2 倾斜边界采用显式工程假设

alpha 表示支持专家集收缩到 ceil(160/alpha)，最小 16。真实路由直方图与 alpha 的映射需要独立样本校准。所有结果标记 extrapolated。当前静态 64 行 Padding 计数仅用于保守计数检查，完整 Ragged Grouped GEMM 预测仍待实现。

## 验证

- 原有 55 项 unittest 通过。
- 当前全量 66 项 unittest 通过，包含 55 项原有测试及 11 项 MiniCPM5 测试。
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

## 外部完成情况 review 复核与系统性 review

复核对象为 phase-1b-m1b-completion-review.md，基线 fd7082f。认可其 M1b 暂不可签收结论。以下按报告 F 编号记录实际状态。

| 意见 | 复核与修复结果 |
| --- | --- |
| F1 / P0 | 成立。完整异构 DAG、MoESpec、驻留策略、七位融合及预测闭环仍未完成。 |
| F2 / P0 | 正式交付管线缺口成立。inventory 是独立盘点格式，对其套用正式 IR schema 的错误数不能视作该格式的校验结果。正式 M1b 交付仍待完成。 |
| F3 / P0 | 成立。版本门禁保留，16 算子消融和 OracleDiffReport 尚未实现，参考锁定提交不可用。 |
| F4 / P0 | 部分修复。Prefill 新增 chunk_size、逐块期望权重读取、历史 KV 读取、KV 写、Embedding、最终 logits 与 DDR 物理下界。完整片上三级账本仍待接通。 |
| F5 / P1 | 已修复当前 token KV 双计，并新增 past_kv_len 和方案核心 DDR 口径。精确回归覆盖累计值。 |
| F6 / P1 | 已修复归约漏乘 28 层及 L1 读写双腿，账本新增独立 split_kv_l1 读写项。全算子 L1/L0 账本仍有 F1 缺口。 |
| F7 / P1 | 部分修复。Dense/Shared 的 gate 和 up 拆分，移除固定 k_tile=512，交由容量 retile。真实边、MoESpec 和驻留仍待完成，线性诊断 Gate 通过仅代表子集。 |
| F8 / P1 | 部分修复。解析函数接受 HardwarePerformanceIR，峰值、带宽、频率、Slice 分区和行对齐从硬件推导，alpha 限为 [1,10]。拓扑仍固定官方样本，直方图仍属代表性计数。 |
| F9 / P1 | 已覆盖所有诊断目录文件的顶层哈希。参考检查增加仓库根目录及 engine 文件校验，输出结构化检查数量和返回码，异常仅记录类型。正式 ContentAddressedStore 主交付仍待 F2。 |
| F10 / P2 | 已更新测试数量与 Decode 错误说明。 |
| F11 / P2 | 已新增 causal_diagonal_included 元数据。 |
| F12 / P2 | 增加物理计数、硬件缩放、CLI 诊断、全部交付文件哈希、诊断五份 schema、alpha 上界及三档单调性测试。 |
| F13 / P2 | 两处测试发现辅助函数增加 .git 或 SNAPSHOT_MANIFEST.json 标识检查。 |

系统性检查覆盖输入边界、参数作用域、因果计数、外部流量、归约层级、硬件缩放、映射选择、参考来源、产物哈希和原有测试回归。常规与 yaml/jinja2/jsonschema 同时禁用路径均通过 66 项测试。ruff 与 git diff --check 通过。主 CLI 含诊断和参考校验实际执行成功，顶层 PARTIAL，参考 BLOCKED。

残留 P0 为 F1、F2、F3，以及 F4 完整片上账本集成。此轮修复尚未满足用户要求的全部认可意见闭环，M1b 签收状态继续为 FAIL。

## 第二轮回归修复

- F14 成立。上一轮把包含绝对路径的 SQLite 本地索引纳入顶层哈希，破坏跨目录确定性。现仅将诊断 JSON、HTML、Markdown 纳入确定性交付清单，SQLite 继续由运行时维护。新增两次完整 CLI 诊断运行，比较顶层 manifest 原始字节并逐项验证内容哈希。
- F15 成立。拒绝布尔 alpha，入口将已加载的 hw 显式传给 Prefill、Decode、三档冒烟及线性诊断。新增 mock 校验硬件对象透传。
- F16 成立。physical_abs_lb_cycles 使用整段一次权重读取及必要外部 I/O 的映射无关口径，新增 mandatory_ddr_lb_cycles。chunk_policy_lb_cycles 使用逐块权重重读和历史 KV 读取，ddr_lb_cycles 保留所选 chunk 工况的 DDR 计数。新增不同 chunk 下物理绝对下界相等、分块策略下界更大的回归。
- F13 残余成立。测试辅助发现函数停止枚举父目录全部检出，只检查显式环境变量和已约定的 hw_cfg_gerrit_work/hw_cfg 目录。新增带 .git 的无关旧检出回归。
- 系统性复核继续确认 F1/F2/F3 未关闭，edges 与 MoESpec 及完整片上账本仍待实现。M1b 放行保持 FAIL。

## 重放

```bash
PYTHONPATH=src python3 -m perf_agent minicpm5 --out-dir ./runs/m1b-inventory
PYTHONPATH=src python3 -m perf_agent minicpm5 --out-dir ./runs/m1b-diagnostics --linear-diagnostics --reference-dir /path/to/arch_model
PYTHONPATH=src python3 -m unittest discover -s tests -q
ruff check src tests
```

## 固定版本 Tier 0 实测更新

Gerrit SSH 的 ai_soc/arch_model HEAD 为 ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b。独立干净检出运行 audit/run_checks.sh，257/257 通过。通过 minicpm5 --reference-dir 指定该检出后，夹具用 Node 加载 engine/arch_engine.ts，与 Python solve_workload 的 everest_rtl_2slice 结果逐项比较。

本轮选定 4 档 M（16、64、128、256）与 4 种 MiniCPM5 投影的笛卡尔积作为固定 16 例。每例原生、关闭描述符/DDR 延迟/L1 效率/启动收尾后的原生、参考 T_critical 三组周期分别记录。实际 0/16 达到 2% 门槛，最大残差 125%。参考版本可用，求解定义与硬件配置的进一步对齐仍是验收阻塞。线性诊断现在以实际执行直方图构造 MoESpec，并将其交给 Gate 2。

## 完整图执行链路复核（740a794 后）

- 完整异构逻辑 DAG 已生成，覆盖 Attention、Norm、Add、RoPE、Gate、SwiGLU、Router 链和显式数据流边。完整静态参数守恒与 Draft 2020-12 workload schema 通过。
- resident_l1 决策累计同时存活的完整张量，fan-out 共享分配，超容张量降级到 materialized_ddr。算子内部 tile buffer 与跨算子驻留的联合容量预算仍需复核。
- 多输入非 MAC 算子逐边累计读取，fan-out 输出按 tensor_id 合并写入。MAC 多输入混合驻留精确计数仍需后续处理。
- Grouped GEMM 按非空专家直方图独立求解，重复行数复用解析结果，累计权重、填充、时延及流量。容量取专家执行峰值。期望 Coupon-Collector 与代表性直方图之间仍存在口径差异，交付不能据此宣告完全预测闭环。
- Attention 纳入 BF16 QK/AV、精确因果三角、历史 KV 与 Split-KV 部分输出/LSE 的 L1 双腿流量。Attention 仍使用复合向量结果表示，MAC 利用率、归约计算和完整容量预算待完善。
- minicpm5 主入口已调用正式 run_perf_analysis，为主 Prefill 和三档 B16 Decode 输出正式四大 IR、RunManifest、Jinja2 报告并经过状态机、缓存与 Gate 1–4。B16 实测四个 Gate 均通过，裁决 PARTIAL，尚有 VAE/RVV TBD。
- 固定参考提交 ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b 已经通过 SSH 取得，干净检出位于 /tmp/m1b-arch-model-ee3b5815，257/257 基线通过。此前“参考不可用”的记录已过时。
- Node.js 驱动已运行 16 个冻结形状并保留参考分项指标。当前消融残差全部超出 2%，最大约 125%，Tier 0 对齐仍失败。主要差异包括 SP_LEN=64 实体行填充、按 N 分片与参考 streaming 调度。必须修正物理模型及可执行消融机制。
- 最新全量 71 项测试、ruff、git diff --check 通过。跨目录确定性测试比较正式 prediction 交付中的 JSON/HTML/Markdown，顶层哈希覆盖这些内容。

### 当前阻塞验收项

1. 七位融合 F1–F7 的真实物理开关和全开/全关对照仍未实现。
2. 完整 128 步 Decode 正式预测仍未产出，当前逐步解析下界与正式单步预测分开存在。
3. RVV parametric_excluded、VAE 参数与运行假设治理仍需对齐冻结验收场景。
4. Attention 复合 MAC 表达、Embedding 查表和 view 零拷贝、跨算子/算子内联合容量以及期望/代表路由口径仍需审查修复。
5. Tier 0 全部 16 算子必须达到残差 <=2%。

以上仍属于 M1b 范围，整体验收保持 FAIL。
