# 系统设计文档 · 共享办公工位推荐特征演进兼容与冷启兜底（`cowork_desk_feats`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：面向企业团队共享办公工位预订推荐场景，围绕空间设施特征视图跨代演进契约、Welford 数值稳定密度归一、团队预订折外时间防穿越编码、空间设施 PSI 漂移与退化分桶评估、新开业园区温度校准与 OOD 拒识兜底、以及批不变（Batch Invariance）填充特征包组装建立完整工程库，并通过 SQLite WAL 乐观锁切换视图世代与联动下游缓存失效对账。
- 使用者与场景：搜推特征工程与精排服务团队在特征视图从 v1 升级到 v2、以及批量新开业园区上线阶段，校验跨代槽位桥接准确性、屏蔽未来预订标签泄露，并保障新园区冷启兜底的校准可信度。
- **业务对象与输出**：对象：企业团队工位预订行为特征流与空间设施特征视图演进契约；结果：完成跨代特征桥接校验与新开业园区冷启兜底的精排特征包
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 特征视图世代库 (`hub_schema_vault`) | 注册半开生效窗视图世代、WAL 乐观锁切版回滚与跨代槽位桥接 | `POST /api/v1/cowork/views/switch` | `src/cowork_desk_feats/hub_schema_vault/contracts.py` `src/cowork_desk_feats/hub_schema_vault/vault_wal.py` `src/cowork_desk_feats/hub_schema_vault/service.py` | `tests/test_hub_schema_vault.py` |
| 工位密度稳定归一 (`desk_density_norm`) | 执行 Welford 单趟与 Chan 并行归约标准化并按世代键缓存 | `POST /api/v1/cowork/density/normalize` | `src/cowork_desk_feats/desk_density_norm/contracts.py` `src/cowork_desk_feats/desk_density_norm/density_scaler.py` `src/cowork_desk_feats/desk_density_norm/service.py` | `tests/test_desk_density_norm.py` |
| 预订折外防穿越盾 (`booking_oof_shield`) | 按团队分组折外平滑编码转化率并严格阻断未来/测试集数据渗透 | `POST /api/v1/cowork/bookings/oof-encode` | `src/cowork_desk_feats/booking_oof_shield/contracts.py` `src/cowork_desk_feats/booking_oof_shield/oof_shield.py` `src/cowork_desk_feats/booking_oof_shield/service.py` | `tests/test_booking_oof_shield.py` |
| 设施漂移与退化评测 (`amenity_psi_detector`) | 计算电话亭/4K屏/光纤分布 PSI 与 JS 散度并安全评估空/全负切片 | `POST /api/v1/cowork/amenities/psi-check` | `src/cowork_desk_feats/amenity_psi_detector/contracts.py` `src/cowork_desk_feats/amenity_psi_detector/amenity_psi.py` `src/cowork_desk_feats/amenity_psi_detector/service.py` | `tests/test_amenity_psi_detector.py` |
| 新园区冷启兜底桥 (`new_park_fallback`) | 基于成熟园区相似度温度缩放校准与 OOD 距离拒识返回稳健 CTR | `POST /api/v1/cowork/parks/cold-fallback` | `src/cowork_desk_feats/new_park_fallback/contracts.py` `src/cowork_desk_feats/new_park_fallback/cold_park_bridge.py` `src/cowork_desk_feats/new_park_fallback/service.py` | `tests/test_new_park_fallback.py` |
| 批不变向量组装器 (`cowork_vector_assembler`) | 对变长设施标签序列与缺失掩码进行批不变填充池化组装 | `POST /api/v1/cowork/vectors/assemble` | `src/cowork_desk_feats/cowork_vector_assembler/contracts.py` `src/cowork_desk_feats/cowork_vector_assembler/vector_packer.py` `src/cowork_desk_feats/cowork_vector_assembler/service.py` | `tests/test_cowork_vector_assembler.py` |
| 演进审计与对账账本 (`desk_feat_audit`) | 持久化切版/缓存失效事件并核验各下游阶段缓存世代一致性 | `GET /api/v1/cowork/audit/reconcile` | `src/cowork_desk_feats/desk_feat_audit/contracts.py` `src/cowork_desk_feats/desk_feat_audit/feat_audit.py` `src/cowork_desk_feats/desk_feat_audit/service.py` | `tests/test_desk_feat_audit.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 版本生效时间窗重叠控制 | 特征视图 v1 与 v2 生效窗口交叉重叠；直觉处理易导致：两代视图同时命中同一时间戳，上线结果随机漂移 | 半开区间 `[effective_from, effective_until)` 判重并给出 `EFFECTIVE_WINDOW_OVERLAP` | `src/cowork_desk_feats/hub_schema_vault/vault_wal.py:44` | `tests/test_hub_schema_vault.py::TestHubSchemaVault::test_overlapping_effective_windows_rejected` |
| 并发更新乐观锁冲突拦截 | 多并发请求使用旧版本号切换视图世代；直觉处理易导致：后到旧提交无条件覆盖新激活版本指针 | SQLite `BEGIN IMMEDIATE` 事务内基于 `optimistic_ver` 乐观锁比对，拒绝陈旧提交并抛出 `STALE_VERSION_CONFLICT` | `src/cowork_desk_feats/hub_schema_vault/vault_wal.py:198` | `tests/test_hub_schema_vault.py::TestHubSchemaVault::test_wal_optimistic_version_rejects_stale_commit` |
| 单趟方差归约与零方差保护 | 园区面积大基数偏移 `1e9 + 1e-4*i` 与零方差全常数工位占比；直觉处理易导致：朴素单趟 `E[x^2]-E[x]^2` 灾难性抵消出负方差/NaN，零方差特征除零崩溃 | 采用 Welford 单趟在线归约与 Chan 并行合并，`eps` 置于 `sqrt(var + eps)` 内，零方差输出 `0.0` 与 `ZERO_VARIANCE_COLLAPSED` | `src/cowork_desk_feats/desk_density_norm/density_scaler.py:25` | `tests/test_desk_density_norm.py::TestDeskDensityNorm::test_welford_avoids_large_offset_catastrophic_cancellation` |
| 时序防穿越与折外隔离 | 训练集混合未来预订事件与验证/测试分片标签；直觉处理易导致：全量统计团队转化率或同折泄漏自身标签，导致离线虚高与线上穿越 | 按 `team_id` 确定性分组折外编码，并严格过滤 `event_ts >= cutoff_ts` 及非 `train` 分片，输出 `FUTURE_BOOKING_LEAKAGE` | `src/cowork_desk_feats/booking_oof_shield/oof_shield.py:43` | `tests/test_booking_oof_shield.py::TestBookingOOFShield::test_test_and_future_label_mutation_invariance` |
| 空集与零正样本安全评测 | 设施 PSI 全零分箱、空查询切片及全负样本冷启切片；直觉处理易导致：`log(0)` 或 `0/0` 除零报错，或在全负桶中输出虚高 `accuracy=1.0` | 分箱采用 `eps_floor` 安全归一，空切片返回 `EMPTY_SLICE`，全负样本桶返回 `ALL_NEGATIVE_BUCKET` 且将 `PR-AUC/F1` 置 `0.0` | `src/cowork_desk_feats/amenity_psi_detector/amenity_psi.py:122` | `tests/test_amenity_psi_detector.py::TestAmenityPSIDetector::test_all_negative_slice_reports_degenerate_and_zero_pr_auc` |
| 置信度校准与分布外拒识 | 远郊孤立微型胶囊仓（OOD）硬套成熟园区锚点并输出高置信度；直觉处理易导致：未校准 Softmax 对分布外园区给出高置信误判与失真 CTR | 温度缩放校准降低 ECE 并叠加标准化距离惩罚与 `ood_z_threshold` 拒识门限，触发 `OOD_CAMPUS_REJECTED` | `src/cowork_desk_feats/new_park_fallback/cold_park_bridge.py:219` | `tests/test_new_park_fallback.py::TestNewParkFallback::test_ood_synthetic_campus_triggers_rejection_gate` |
| 单条与拼批推理结果一致性 | 长短悬殊设施标签序列拼批（`batch=8`）后短样本向量与单条（`batch=1`）不一致；直觉处理易导致：跨样本批内统计或未屏蔽 Padding 零值拉偏短样本池化特征 | 逐行锁定 `slot_mask` 与 `seq_mask`，仅在有效标签步上做均值池化，保证 `batch=1` 与 `batch=8` 误差 `< 1e-6` | `src/cowork_desk_feats/cowork_vector_assembler/vector_packer.py:40` | `tests/test_cowork_vector_assembler.py::TestCoworkVectorAssembler::test_batch_1_vs_padded_batch_8_identical_within_tolerance` |
| 版本与参数变更缓存自动失效 | 视图世代切换或父系链路成环后，下游阶段继续命中陈旧特征缓存；直觉处理易导致：修改槽位或切换版本后仍静默读取旧版 `desk_density_norm`/`new_park_fallback`/`cowork_vector_assembler` 缓存 | 父链环检测拒绝成环，切版时计算 `generation_hash`，由系统按视图族裁定共存范围（共存上限 + 在途租约 + 保留窗）后 drain 其余旧缓存，并输出带对账的切版回执 | `src/cowork_desk_feats/core/cache_coexistence.py:177` `src/cowork_desk_feats/desk_feat_audit/cutover_receipt.py:193` | `tests/test_generation_coexistence.py` |
| 多族并发切版互相误伤 | 切换甲视图族世代时，乙族仍有效的缓存被全局 `generation_hash != active` 扫成 `stale`；直觉处理易导致：跨族缓存被误标失效或作废 | 缓存写路径登记 `view_family` 归属；切版、失效、对账均按族作用域过滤，他族条目计入 `foreign_untouched_count` 并保持 `valid` | `src/cowork_desk_feats/core/cache_coexistence.py:216` | `tests/test_generation_coexistence.py::TestMultiFamilyConcurrency` |
| 在途请求集中穿透与旧代延迟退场 | 切版后立即全量 drain 会让仍读旧代的在途请求穿透；反之无限保留又推迟旧代退场；直觉处理易导致：二者只能二选一 | 系统单点裁定：同族旧代仅在共存上限内、且持有效在途租约/读宽限/保留窗时保留（`in_flight`/`draining`），其余立即 drain；租约到期由 sweep 统一回收 | `src/cowork_desk_feats/core/cache_coexistence.py:177` | `tests/test_generation_coexistence.py::TestCutoverLifecycle::test_in_flight_pin_protects_old_generation_across_cutover` |
| 已激活世代原地改写与晚到旧批复活的指纹分裂 | 改写已激活世代会分裂新旧版本指纹；晚到旧批会把已 drain 的旧缓存重新写回 `valid` | 激活世代不可变（`ACTIVATED_GENERATION_IMMUTABLE`）；旧代写入比对族内激活 hash 后返回 `LATE_BATCH_REJECTED` | `src/cowork_desk_feats/hub_schema_vault/vault_wal.py:198` `src/cowork_desk_feats/core/cache_coexistence.py:388` | `tests/test_generation_coexistence.py::TestCutoverLifecycle` |

## 4. 核心不变式与一致性约束

- 数值对账不变量：Welford 标准化在大偏移量序列下相对高精度 `Decimal` 参考基线的均值和方差误差保持 `< 1e-10`，零方差常数序列输出有限 `0.0`。
- 防穿越不变量：任意修改 `valid`/`test` 分片或 `event_ts >= cutoff_ts` 预订记录的标签与时间，训练集特征值保持逐位不变。
- 批不变不变量：同一工位样本在 `batch=1` 独立推理与混合长短 `batch=8` 填充批推理下的稠密向量最大绝对误差 `< 1e-6`。
- 跨模块缓存不变量：`hub_schema_vault` 切换世代后，`desk_feat_audit` 在**族域内**核验 `obsolete_valid_entries == 0` 且 `is_consistent == True`；同族旧代 `valid` 条目仅可作为纳入共存上限的在途/保留租约（`coexisting_valid_entries`），他族条目不计入本族对账。
- 多族隔离不变量：切换视图族 A 的世代不得改变族 B 任何缓存条目的 `status`；族 B 的对账结果保持 `is_consistent == True`。
- 切版回执不变量：一次切版输出 `zero_residue_verified == True`（无残留旧代 `valid`、无晚到复活条目），且 `optimistic_ver` 与切版重试次数无关（重试为 `IDEMPOTENT_REPLAY`）。

## 5. 运行边界与非目标范围

- 本库面向纯 CPU 离线与准在线特征工程校验，不包含分布式 Spark/Flink 流式引擎调度或 GPU CUDA 张量核实现。
