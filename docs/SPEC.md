# 契约与数学规格说明 (`cowork_desk_feats`)

## 1. 数据契约与模块边界

本工程采用物理子包隔离与无环有向图（DAG）依赖：
- `hub_schema_vault` 仅依赖 `core.hub_sqlite`；
- `desk_density_norm`、`new_park_fallback`、`cowork_vector_assembler`、`desk_feat_audit` 仅通过 `hub_schema_vault.contracts` 获取激活世代摘要；
- `booking_oof_shield` 与 `amenity_psi_detector` 为自足无状态算法子包，仅依赖 `core.hub_sqlite` 原因码与错误类型；
- 跨子包禁止直接导入内部算法文件，仅由顶层 `pipeline.py`、`cli.py`、`server.py` 编排各模块 `service`。

### 1.1 特征视图与桥接契约 (`hub_schema_vault`)
- 生效窗口采用半开区间 $[t_{\text{from}}, t_{\text{until}})$；当 $t_{\text{until}}$ 为 `null` 时表示开放上界。
- 两区间 $[s_1, e_1)$ 与 $[s_2, e_2)$ 重叠当且仅当 $s_1 < e_2 \land s_2 < e_1$；相邻端点 $e_1 = s_2$ 不重叠。
- 跨代桥接算子：
  - `affine`: $y = \alpha x + \beta$
  - `log1p_scale`: $y = \alpha \ln(1 + \max(0, x)) + \beta$
  - `clip_ratio`: $y = \operatorname{clip}(\alpha x + \beta, 0, 1)$
- 世代指纹：$\text{generation\_hash} = \operatorname{SHA256}(\text{code\_version} \parallel \text{canonical\_json}(\text{generation}))$。

## 2. 核心算法与数学容限

### 2.1 Welford 单趟标准化与并行合并 (`desk_density_norm`)
对输入观测序列 $x_1, \dots, x_n$，在线维护计数 $k$、均值 $\mu_k$ 与二阶距累积 $M_{2,k}$：
$$\delta = x_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta}{k}, \quad M_{2,k} = M_{2,k-1} + \delta (x_k - \mu_k)$$
总体方差 $\sigma^2 = \max(0, M_{2,n} / n)$，安全标准差 $\sigma_{\text{safe}} = \sqrt{\sigma^2 + \varepsilon}$（默认 $\varepsilon = 10^{-8}$）。
- 当 $\sigma^2 \le 10^{-12}$ 或 $n < 2$ 时标记 `ZERO_VARIANCE_COLLAPSED` 并输出 $z = 0.0$。
- 相对 `decimal.Decimal` 高精度参考实现，大偏移（$10^9 + 10^{-4}i$）场景绝对误差容限 `atol = 1e-10`。

### 2.2 团队分组折外编码 (`booking_oof_shield`)
- 分组折号：$f(\text{team\_id}) = \operatorname{int}(\operatorname{SHA256}(\text{seed} \parallel \text{team\_id})[:12], 16) \bmod K$。
- 拟合样本集合严格满足：$\text{split} = \text{train} \land t_{\text{event}} < t_{\text{cutoff}}$。
- 样本 $i$（所属折 $f_i$）的平滑折外转化率：
$$\hat{r}_{\text{OOF}}(i) = \frac{\sum_{j \in \text{train}, f_j \neq f_i, g_j = g_i} y_j + m \cdot \bar{p}_{-f_i}}{\sum_{j \in \text{train}, f_j \neq f_i, g_j = g_i} 1 + m}$$
其中 $m = 8.0$ 为平滑权重，$\bar{p}_{-f_i}$ 为非 $f_i$ 折训练先验。

### 2.3 设施分布漂移 PSI 与退化切片 (`amenity_psi_detector`)
对基准分布 $P$ 与当前分布 $Q$（总和均需 $> 0$），按 $\varepsilon_{\text{floor}} = 10^{-6}$ 下限裁剪并重归一后计算：
$$\text{PSI} = \sum_{i=1}^{B} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right), \quad \text{JS}(P \parallel Q) = \frac{1}{2}\left(\text{KL}(P \parallel M) + \text{KL}(Q \parallel M)\right)$$
- 告警阈值：`warn >= 0.15`，`alert >= 0.25`。
- 退化切片状态码：`EMPTY_SLICE`（$n=0$ 或分布全零）、`ALL_NEGATIVE_BUCKET`（$n_+ = 0$）、`SINGLE_CLASS_DEGENERATE`（$n_- = 0$）。

### 2.4 新园区冷启桥接与 OOD 拒识 (`new_park_fallback`)
以成熟园区（$\text{warm\_bookings} \ge 12$）特征均值 $\mu$、标准差 $\sigma$ 对新园区特征向量 $x$ 标准化得 $z = (x - \mu) / \sigma$，计算对角马氏距离：
$$d_{\text{OOD}}(x) = \sqrt{\frac{1}{D} \sum_{d=1}^{D} z_d^2}$$
对 Top-$K$ 余弦相似度对数几率 $s_k = 4 \cdot \cos(z, z_k)$ 应用温度缩放 Softmax（$T = 1.65$）与距离能量衰减因子 $\exp(-0.35 \cdot \max(0, d_{\text{OOD}} - 1.5))$ 计算校准置信度。当 $d_{\text{OOD}} > 4.25$ 或校准置信度 $< 0.35$ 时触发 `OOD_CAMPUS_REJECTED` 并回退至全局成熟园区先验 CTR。

### 2.5 批不变填充特征包 (`cowork_vector_assembler`)
每条候选记录的数值槽位乘以行内 `slot_mask`，变长设施标签序列按 `seq_mask` 屏蔽填充位后在有效步长上平均池化。任意样本在 `batch=1` 与混合长短 `batch=8` 输出稠密向量的最大绝对误差满足 `atol < 1e-6`。

## 3. 随机种子与原因码表

- 默认随机种子：`COWORK_SEED=5715`（全部哈希分组与标签投影均确定性计算，不依赖全局 `random` 状态）。
- 主要原因码：`OK`、`EFFECTIVE_WINDOW_OVERLAP`、`STALE_VERSION_CONFLICT`、`SCHEMA_CYCLE_DETECTED`、`BRIDGE_SLOT_MISSING`、`ZERO_VARIANCE_COLLAPSED`、`FUTURE_BOOKING_LEAKAGE`、`TEST_SPLIT_CONTAMINATION`、`EMPTY_SLICE`、`ALL_NEGATIVE_BUCKET`、`OOD_CAMPUS_REJECTED`、`COLD_PARK_BRIDGED`、`WARM_PARK_DIRECT`、`STALE_CACHE_INVALIDATED`、`BATCH_INVARIANCE_VERIFIED`、`GENERATION_RECONCILED`、`GENERATION_COEXISTING`、`CACHE_COEXISTENCE_RETAINED`、`CACHE_DRAINED`、`ACTIVATED_GENERATION_IMMUTABLE`、`LATE_BATCH_REJECTED`、`IDEMPOTENT_REPLAY`。

## 4. 多族并发与多世代缓存共存生命周期

切版入口（`switch_view_and_propagate` / `POST /api/v1/cowork/views/switch`）在完成 WAL 乐观锁指针切换后，由系统对"共存范围"作单点裁定，并输出一份带对账结果的切版回执（cutover receipt）。

### 4.1 命名与边界

- **视图族（view family）**：逻辑上独立演进的一组世代（如 `cowork_desk_rank` 与 `cowork_suite_rank`）。缓存条目通过写路径登记 `stage_cache_coexistence` 的 `view_family`，回退时按其 `generation_id` 在 `feature_view_generations` 反查归属。
- 裁定与失效**只作用于当前切换族**；他族的 `valid` 缓存既不被误标 `stale`，也不被作废。

### 4.2 共存裁定规则（按优先级）

令 $A$ 为切换后的激活世代，$P$ 为 `cache_coexistence` 策略：

1. 归属他族的条目：跳过，计入 `foreign_untouched_count`。
2. `generation_hash == active_hash` 的条目：置 `valid` 并登记 `phase=active`。
3. 同族非激活旧代条目，若同 hash 已被记 `stale`：删除其租约记录后计入 drained。
4. 其余同族旧代 `valid` 条目保留当且仅当：
   - 落在共存上限内（该族按 `schema_version DESC` 取最近 $P.\text{max\_coexisting\_generations}-1$ 个非激活世代）；
   - 且满足以下之一：存在显式/有效 in-flight 租约（`pinned_until >= now`）、`last_read_at` 落在读宽限窗 $P.\text{in\_flight\_grace\_seconds}$ 内（该窗 $>0$ 才生效）、写入时间落在保留窗 $P.\text{retention\_seconds}$ 内（该窗 $>0$ 才生效）。
   
   显式 pin 是唯一允许突破共存上限的通道（租约本身限时）。否则一律 drain 为 `stale` 并删除租约记录。

保留条目记为 `phase=in_flight`（存在租约）或 `draining`（仅靠保留窗）。`retention_seconds=0` 且 `in_flight_grace_seconds=0` 时退化为"立即全量退场"，即零旧代残留。

### 4.3 在途读取与延迟退场

- in-flight 租约：`pin_cache_entry(stage, cache_key, ttl)` 将 `pinned_until` 设为 `now + ttl`；切版保留该条目，在途请求在租约内仍可命中旧代。
- 租约到期后由 `sweep_expired_coexistence(view_family, policy, now)` 统一 drain；对账中"旧代仍 valid 但已非可接纳租约"的条目计为 `obsolete_valid_entries`。

### 4.4 不可变指纹与晚到批

- 已激活世代（出现在 `active_view_pointer` 或 `view_switch_history`）不得原地改写：同 `generation_id` 携带不同内容重注册抛出 `ACTIVATED_GENERATION_IMMUTABLE`，须落新 `generation_id`。
- 晚到旧批写入：若 `generation_id` 可归属某族且其 hash 非该族当前激活 hash，写路径拒绝并返回 `LATE_BATCH_REJECTED`，不置 `valid`、不复活已 drain 缓存（`DensityNormReport.cache_write_rejected=True`）。

### 4.5 幂等重试

- 目标已是激活世代且 `expected_version == current`（重试或重复投递）：不新增版本号，返回 `IDEMPOTENT_REPLAY`，`optimistic_ver` 保持不变。
- 目标已是激活世代且 `expected_version == current - 1`：视为写已落地的重试，同样不新增版本。
- `view_switch_history` 以 `(view_family, to_version)` 主键保证版本号唯一，重试不新增版本。

### 4.6 切版回执字段

| 字段 | 含义 |
| --- | --- |
| `zero_residue_verified` | `obsolete_valid_entries == 0` 且无晚到复活条目 |
| `coexistence.retained_cache_count` / `drained_cache_count` | 保留 / 退场的同族缓存条目数 |
| `coexistence.retained_generation_ids` / `drained_generation_ids` | 保留 / 退场的世代集合 |
| `coexistence.in_flight_protected` | 本次切版是否保护了在途旧代条目 |
| `coexistence.foreign_untouched_count` | 观察到他族缓存并保持不动的条目数 |
| `is_retry` / `version_unchanged` | 是否幂等重试 / 版本号是否未变 |
| `activated_generation_immutable` | 激活世代指纹未被改写 |
| `late_batch_rejections` | 发现的晚到旧批复活条目（应为空） |
| `reconciliation` | 族域内 `obsolete_valid_entries`、`coexisting_valid_entries` 与逐阶段对账 |
| `policy` | 本次裁定的共存策略快照 |

### 4.7 共存策略配置

`configs/cowork_feature_policy.json` 的 `cache_coexistence`：

- `retention_seconds`（默认 `0`）：新写入旧代缓存的延迟退场窗；`0` 表示切版即 drain。
- `in_flight_grace_seconds`（默认 `0`）：按 `last_read_at` 自动保护的在途读宽限；`0` 表示不按读时间保留。
- `default_pin_ttl_seconds`（默认 `30`）：显式 pin 的默认租约。
- `max_coexisting_generations`（默认 `2`）：含激活世代在内允许 coexist 的世代数上限。

`switch_view_and_propagate` 与 `POST /views/switch` 还接受 `coexist_retention_seconds` / `coexist_in_flight_grace_seconds` 覆盖单次切版策略。
