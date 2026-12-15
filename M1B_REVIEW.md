# Phase 1B M1b 系统复审

审查基线为功能分支 feat/phase-1b-minicpm5 的 7e9a14c，验收依据为方案 §8.1。修复范围覆盖四轮独立评审及 F25–F29。原评审可从 Cursor 本地存储的 phase-1b-m1b-completion-review.md 读取。

## 修复与反例核销

| 发现 | 修复与验证 |
| --- | --- |
| F3 / F21 | 增加 reference-only everest 两 Slice Python 连续任务解析内核。Node 导出形状无关配置，独立执行参考引擎。原生四开关以正向开销参与计算，关闭开关产生 aligned 结果。锁定 ee3b5815 自检 257/257，16/16 残差为 0，32/32 映射合法。 |
| F25 | 递归区间端点透传每 Slice 行对齐。Prefill/Decode、双融合掩码逐算子与整图均核对合法低端和单播高端。 |
| F17 / F26 | Attention 有效 MAC 纳入混合精度利用率与瀑布。TAE 与 unhidden 周期分区闭合。物理绝对下界采用不可消除矩阵工作与必需 DDR，两类切片各 128 个融合掩码一致。 |
| F7 / F18 | 完整模型按冻结构图契约核验算子、参数、源信息和全部数据流边。覆盖改名空边、缺 Q、错层 KV、自报参数清零等反例。共享专家与路由专家均按 4×16 行发射并交叉校验。 |
| F20 | FIFO 从生产者稳态 L1 写和消费者 L1 读移除。校验映射两端、边以及执行账本字节。TRANS 双缓冲纳入容量。 |
| F27 | 旧 API RMSNorm 的空 param_count 从通道数推断，64-cycle 回归通过。 |
| F28 / F22 | 每个正式步骤要求四项唯一且正确 ID 的 Gate。FAILED、空/重复/未知 Gate 使整包 FAILED、CLI 非零，失败序列累计为空。 |
| F29 / F1 / F2 | 双掩码各 128 步 Decode 全部正式运行并持久化 bundle、区间、Gate、SQLite。根 IR 汇总 264 个切片。参考路径使用 M1B_REFERENCE_DIR，线性诊断 replay 含 out-dir。 |
| F8 / F9 / F14 / F15 / F16 / F19 / F23 / F24 | 保留硬件透传、alpha 输入校验、显式工件哈希、物理下界与分块下界拆分、Norm/KV 必需 DDR、无偏 Router 语义及状态标签修复，并执行回归。 |

## 场景假设与范围

默认 scenario 显式增加 vae_elem_per_cycle_per_slice=64，使实际触及的 VAE 参数可冻结。该值由本轮实现选择，属于可覆盖 ASSUMED 参数，报告挂载 SCENARIO_ASSUMED。TRANS=64、RVV=parametric_excluded 和块量化限制=false 同时生效。official 对未决参数输出 PARTIAL 与区间。

Tier 0 使用独立 Python reference-only 解析内核，与生产四 Slice tiled solver 分别运行。其结果证明冻结重叠算子范围的模型对齐。全部交付保持 M1b Level 1 解析范围。

## 系统测试

- 快速回归 106 项通过，其中 3 项可选参考测试另行在锁定参考检出下通过。
- 图对抗回归 10/10，物理回归 9/9，交付故障注入 3/3，Tier 0 6/6。
- M1a 原 55 项通过。真实 hw_cfg check.sh 为 51 项通过，skipped=1。
- ruff 与 git diff --check 通过。
- 最新回归批次 106 项全部通过，耗时 1,615.348 秒，包含真实 CLI 诊断交付与跨目录复播。完整 128 步确定性、硬件透传与全部融合掩码检查另有完整交付审计及针对性回归覆盖。
- 修复前启动的全量进程运行 109 项，记录 1 个 isolated-view 失败和 3 个模块迁移期间的导入错误，耗时 4,233.379 秒。该进程加载了修复前代码。最终代码下这些用例已单独重新验证，完整物理回归、Tier 0 回归与上述最新 106 项回归均通过。
- 首次完整包 264 个预测、1056 项 Gate 通过，1325 份正式 JSON 经仓内和 Draft 2020-12 双引擎校验为零错误。SQLite 中 264 个唯一 run_id。旧三 override 场景仅因 VAE 未冻结返回 PARTIAL。

## 最终冻结场景实测

显式 VAE=64 的完整运行输出到 /tmp/m1b-complete-dec15。根裁决为 COMPLETE，unresolved_items 为空。264 个预测均完成。

| 指标 | 全关融合 | 全开融合 |
| --- | --- | --- |
| Prefill cycles | 1,840,291,927.669118 | 1,749,869,520.139706 |
| Prefill 有效利用率 | 56.284354% | 59.192780% |
| Prefill 物理绝对下界 | 1,035,796,416 | 1,035,796,416 |
| Decode 首步 cycles | 18,786,114.292279 | 18,597,426.115809 |
| Decode 首步物理绝对下界 | 11,112,960.25 | 11,112,960.25 |
| 128 步 Decode cycles | 2,406,443,301.411765 | 2,382,291,214.823529 |

安装项目后，将 M1B_REFERENCE_DIR 指向干净的 ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b 检出并执行以下命令。根清单同样保存可执行复播命令。

```bash
perf-agent minicpm5 --out-dir minicpm5-replay --reference-dir "$M1B_REFERENCE_DIR" --override vae_elem_per_cycle_per_slice=64
```

相同显式 override 在不同目录、禁用 PyYAML/Jinja2/jsonschema 后完整重播，2123/2123 工件字节一致，根清单字节一致。确定性签名为 e1836be8d5fa3529bcb372ad641edb14508051c4fd7ca7a2fad4f6806a23021b。默认内置 override 与显式 CLI override 的 replay_command 文本不同，按各自 manifest 分别复现。

最终冻结场景的独立审计覆盖 1,325 份正式 JSON，仓内校验与 Draft 2020-12 校验均为零错误。264 个预测记录具有 264 个唯一 SQLite run_id，1,056 项 Gate 全部通过，根 verdict 为 COMPLETE，Tier 0 状态为 ALIGNED。根清单工件哈希与逐步周期均与实际文件核对一致。
