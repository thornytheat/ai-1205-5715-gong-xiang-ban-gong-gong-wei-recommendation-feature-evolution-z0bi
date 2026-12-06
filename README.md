> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# `cowork_desk_feats` · 共享办公工位推荐特征演进兼容与冷启兜底

`cowork_desk_feats` 是一个零第三方依赖、纯 Python 3.11 标准库实现的搜索与推荐线上特征工程引擎，服务于企业团队共享办公工位（开放工位 / 独立套间）预订推荐系统。工程核心解决特征视图从 v1 演进到 v2 时的跨代槽位桥接、SQLite WAL 乐观锁切版与下游缓存联动失效、团队预订折外防穿越编码、空间设施分布漂移监测以及新开业园区冷启相似度校准与 OOD 拒识兜底。

## 工程结构

- `src/cowork_desk_feats/core/hub_sqlite.py`：SQLite WAL 事务连接池、只读目录临时路径回退、原子 JSON 写入、规范哈希与原因码定义。
- `src/cowork_desk_feats/hub_schema_vault/`（M1）：半开生效窗口校验、SQLite WAL 乐观锁版本切换、父系环检测与跨代特征桥接。
- `src/cowork_desk_feats/desk_density_norm/`（M2）：Welford 单趟在线标准化、Chan 并行合并、零方差退化保护与世代键缓存。
- `src/cowork_desk_feats/booking_oof_shield/`（M3）：按 `team_id` 确定性分组折外平滑编码与 UTC 时间截断防穿越过滤。
- `src/cowork_desk_feats/amenity_psi_detector/`（M4）：设施分布 PSI / JS 散度漂移告警，以及空切片/全负样本桶安全评测指标。
- `src/cowork_desk_feats/new_park_fallback/`（M5）：成熟园区相似度索引、温度缩放 ECE 校准与 OOD 距离拒识门限。
- `src/cowork_desk_feats/cowork_vector_assembler/`（M6）：带 `slot_mask` 与 `seq_mask` 的批不变变长设施序列填充与向量打包。
- `src/cowork_desk_feats/desk_feat_audit/`（M7）：演进事件审计台账、跨模块世代缓存一致性对账与原子快照导出。
- `src/cowork_desk_feats/core/cache_coexistence.py`：视图族作用域的多世代缓存共存裁定（共存上限、在途租约、延迟退场、晚到旧批拒写）。
- `src/cowork_desk_feats/desk_feat_audit/cutover_receipt.py`：切版入口交付的切版回执（共存裁定 + 对账 + 零残留校验 + 幂等重试证据）。
- `src/cowork_desk_feats/pipeline.py`、`cli.py`、`server.py`：跨模块编排流水线、命令行入口与标准库 `ThreadingHTTPServer` HTTP JSON API。
- `sample_data/`：包含企业团队工位预订流、园区空间设施目录与退化边界测试数据。

## 快速运行（Python 3.11 纯标准库）

### 1. 运行全量单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 演示与退化场景验收

```bash
PYTHONPATH=src python3 -m cowork_desk_feats.cli demo
PYTHONPATH=src python3 -m cowork_desk_feats.cli degraded
```

### 3. 切版并导出带对账的切版回执

```bash
PYTHONPATH=src python3 -m cowork_desk_feats.cli --db-path /tmp/cowork.sqlite switch-view \
  --family cowork_desk_rank --target gen_v2_unified_desk --expected-version 1 \
  --receipt /tmp/cutover_receipt.json
```

回执包含 `coexistence`（保留/退场条目数与世代集合、他族未动计数、在途保护标记）、`reconciliation`（族域内 `obsolete_valid_entries` / `coexisting_valid_entries`）、`zero_residue_verified`、`is_retry` / `version_unchanged` 与 `late_batch_rejections`。详见 [docs/SPEC.md](docs/SPEC.md) 第 4 节。

HTTP 等价入口：

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/cowork/views/switch -d '{
  "view_family": "cowork_desk_rank",
  "target_generation_id": "gen_v2_unified_desk",
  "expected_version": 1
}'
curl -s -X POST http://127.0.0.1:8000/api/v1/cowork/cache/coexistence/pin -d '{"stage_name":"desk_density_norm","cache_key":"...","ttl_seconds":30}'
curl -s -X POST http://127.0.0.1:8000/api/v1/cowork/cache/coexistence/sweep -d '{"view_family":"cowork_desk_rank"}'
```

### 4. 启动标准库 HTTP API 服务（默认容器端口 `8000`，宿主机映射 `18615`）

```bash
PYTHONPATH=src python3 -m cowork_desk_feats.server --host 0.0.0.0 --port 8000
```

健康检查与路由索引：

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/routes
```

### 5. Docker Compose 构建与运行

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18615/healthz
docker compose down --remove-orphans
```
