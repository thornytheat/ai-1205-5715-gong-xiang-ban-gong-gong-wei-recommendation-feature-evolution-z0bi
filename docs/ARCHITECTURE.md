# 架构与核心设计 · `cowork_desk_feats` · 共享办公工位推荐特征演进兼容与冷启兜底

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：面向企业团队共享办公工位预订推荐场景，围绕空间设施特征视图跨代演进契约、Welford 数值稳定密度归一、团队预订折外时间防穿越编码、空间设施 PSI 漂移与退化分桶评估、新开业园区温度校准与 OOD 拒识兜底、以及批不变（Batch Invariance）填充特征包组装建立完整工程库，并通过 SQLite WAL 乐观锁切换视图世代与联动下游缓存失效对账。
- **业务场景**：搜推特征工程与精排服务团队在特征视图从 v1 升级到 v2、以及批量新开业园区上线阶段，校验跨代槽位桥接准确性、屏蔽未来预订标签泄露，并保障新园区冷启兜底的校准可信度。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 特征视图世代库 (`hub_schema_vault`) | 注册半开生效窗视图世代、WAL 乐观锁切版回滚与跨代槽位桥接 | `src/cowork_desk_feats/hub_schema_vault/contracts.py` `src/cowork_desk_feats/hub_schema_vault/vault_wal.py` `src/cowork_desk_feats/hub_schema_vault/service.py` | `tests/test_hub_schema_vault.py` |
| 工位密度稳定归一 (`desk_density_norm`) | 执行 Welford 单趟与 Chan 并行归约标准化并按世代键缓存 | `src/cowork_desk_feats/desk_density_norm/contracts.py` `src/cowork_desk_feats/desk_density_norm/density_scaler.py` `src/cowork_desk_feats/desk_density_norm/service.py` | `tests/test_desk_density_norm.py` |
| 预订折外防穿越盾 (`booking_oof_shield`) | 按团队分组折外平滑编码转化率并严格阻断未来/测试集数据渗透 | `src/cowork_desk_feats/booking_oof_shield/contracts.py` `src/cowork_desk_feats/booking_oof_shield/oof_shield.py` `src/cowork_desk_feats/booking_oof_shield/service.py` | `tests/test_booking_oof_shield.py` |
| 设施漂移与退化评测 (`amenity_psi_detector`) | 计算电话亭/4K屏/光纤分布 PSI 与 JS 散度并安全评估空/全负切片 | `src/cowork_desk_feats/amenity_psi_detector/contracts.py` `src/cowork_desk_feats/amenity_psi_detector/amenity_psi.py` `src/cowork_desk_feats/amenity_psi_detector/service.py` | `tests/test_amenity_psi_detector.py` |
| 新园区冷启兜底桥 (`new_park_fallback`) | 基于成熟园区相似度温度缩放校准与 OOD 距离拒识返回稳健 CTR | `src/cowork_desk_feats/new_park_fallback/contracts.py` `src/cowork_desk_feats/new_park_fallback/cold_park_bridge.py` `src/cowork_desk_feats/new_park_fallback/service.py` | `tests/test_new_park_fallback.py` |
| 批不变向量组装器 (`cowork_vector_assembler`) | 对变长设施标签序列与缺失掩码进行批不变填充池化组装 | `src/cowork_desk_feats/cowork_vector_assembler/contracts.py` `src/cowork_desk_feats/cowork_vector_assembler/vector_packer.py` `src/cowork_desk_feats/cowork_vector_assembler/service.py` | `tests/test_cowork_vector_assembler.py` |
| 演进审计与对账账本 (`desk_feat_audit`) | 持久化切版/缓存失效事件并核验各下游阶段缓存世代一致性 | `src/cowork_desk_feats/desk_feat_audit/contracts.py` `src/cowork_desk_feats/desk_feat_audit/feat_audit.py` `src/cowork_desk_feats/desk_feat_audit/service.py` | `tests/test_desk_feat_audit.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 特征视图 v1 与 v2 生效窗口交叉重叠：半开区间 `[effective_from, effective_until)` 判重并给出 `EFFECTIVE_WINDOW_OVERLAP` | `src/cowork_desk_feats/hub_schema_vault/vault_wal.py:44` | `tests/test_hub_schema_vault.py::TestHubSchemaVault::test_overlapping_effective_windows_rejected` |
| INV-02 | 多并发请求使用旧版本号切换视图世代：SQLite `BEGIN IMMEDIATE` 事务内基于 `optimistic_ver` 乐观锁比对，拒绝陈旧提交并抛出 `STALE_VERSION_CONFLICT` | `src/cowork_desk_feats/hub_schema_vault/vault_wal.py:198` | `tests/test_hub_schema_vault.py::TestHubSchemaVault::test_wal_optimistic_version_rejects_stale_commit` |
| INV-03 | 园区面积大基数偏移 `1e9 + 1e-4*i` 与零方差全常数工位占比：采用 Welford 单趟在线归约与 Chan 并行合并，`eps` 置于 `sqrt(var + eps)` 内，零方差输出 `0.0` 与 `ZERO_VARIANCE_COLLAPSED` | `src/cowork_desk_feats/desk_density_norm/density_scaler.py:25` | `tests/test_desk_density_norm.py::TestDeskDensityNorm::test_welford_avoids_large_offset_catastrophic_cancellation` |
| INV-04 | 训练集混合未来预订事件与验证/测试分片标签：按 `team_id` 确定性分组折外编码，并严格过滤 `event_ts >= cutoff_ts` 及非 `train` 分片，输出 `FUTURE_BOOKING_LEAKAGE` | `src/cowork_desk_feats/booking_oof_shield/oof_shield.py:43` | `tests/test_booking_oof_shield.py::TestBookingOOFShield::test_test_and_future_label_mutation_invariance` |
| INV-05 | 设施 PSI 全零分箱、空查询切片及全负样本冷启切片：分箱采用 `eps_floor` 安全归一，空切片返回 `EMPTY_SLICE`，全负样本桶返回 `ALL_NEGATIVE_BUCKET` 且将 `PR-AUC/F1` 置 `0.0` | `src/cowork_desk_feats/amenity_psi_detector/amenity_psi.py:122` | `tests/test_amenity_psi_detector.py::TestAmenityPSIDetector::test_all_negative_slice_reports_degenerate_and_zero_pr_auc` |
| INV-06 | 远郊孤立微型胶囊仓（OOD）硬套成熟园区锚点并输出高置信度：温度缩放校准降低 ECE 并叠加标准化距离惩罚与 `ood_z_threshold` 拒识门限，触发 `OOD_CAMPUS_REJECTED` | `src/cowork_desk_feats/new_park_fallback/cold_park_bridge.py:219` | `tests/test_new_park_fallback.py::TestNewParkFallback::test_ood_synthetic_campus_triggers_rejection_gate` |
| INV-07 | 长短悬殊设施标签序列拼批（`batch=8`）后短样本向量与单条（`batch=1`）不一致：逐行锁定 `slot_mask` 与 `seq_mask`，仅在有效标签步上做均值池化，保证 `batch=1` 与 `batch=8` 误差 `< 1e-6` | `src/cowork_desk_feats/cowork_vector_assembler/vector_packer.py:40` | `tests/test_cowork_vector_assembler.py::TestCoworkVectorAssembler::test_batch_1_vs_padded_batch_8_identical_within_tolerance` |
| INV-08 | 视图世代切换或父系链路成环后，下游阶段继续命中陈旧特征缓存：父链环检测拒绝成环，切版时计算 `generation_hash` 并由系统按视图族裁定共存范围（上限 + 在途租约）后 drain 其余旧缓存，再由审计账本对账 | `src/cowork_desk_feats/core/cache_coexistence.py:177` | `tests/test_generation_coexistence.py::TestCoexistencePolicy::test_default_policy_drains_old_generation_with_zero_residue` |
| INV-09 | 甲族切版时乙族有效缓存被误标失效：缓存写路径登记 `view_family` 归属，切版/失效/对账均按族作用域过滤，他族条目计入 `foreign_untouched_count` 且保持 `valid` | `src/cowork_desk_feats/core/cache_coexistence.py:216` | `tests/test_generation_coexistence.py::TestMultiFamilyConcurrency::test_switching_family_a_does_not_invalidate_family_b_caches` |
| INV-10 | 已激活世代被原地改写导致新老指纹分裂：激活世代的 `generation_hash` 不可变更，重注册不同内容抛出 `ACTIVATED_GENERATION_IMMUTABLE` | `src/cowork_desk_feats/hub_schema_vault/vault_wal.py:198` | `tests/test_generation_coexistence.py::TestCutoverLifecycle::test_activated_generation_cannot_be_rewritten_in_place` |
| INV-11 | 晚到旧批复活已 drain 的旧缓存：写路径比对族内激活 hash，旧代写入返回 `LATE_BATCH_REJECTED` 且不落 `valid` | `src/cowork_desk_feats/core/cache_coexistence.py:388` | `tests/test_generation_coexistence.py::TestCutoverLifecycle::test_late_old_batch_cannot_resurrect_drained_cache` |
| INV-12 | 切版重试新增版本号：目标已是激活世代且版本未变时返回 `IDEMPOTENT_REPLAY` 并保持 `optimistic_ver`，`view_switch_history` 主键防重复 | `src/cowork_desk_feats/hub_schema_vault/vault_wal.py:307` | `tests/test_generation_coexistence.py::TestCutoverLifecycle::test_switch_retry_is_idempotent_and_does_not_add_version` |
