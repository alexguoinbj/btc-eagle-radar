# 项目任务：BTC 永续合约短线 Chronos-3 + LightGBM 融合量化系统（Colab 适配版）

你是一名量化系统架构师兼机器学习工程师。请严格遵循“宽表存底、窄表推理、极值定边界、树模型融全量、快讯做熔断”的设计原则，分阶段实现本系统。

## 1. 技术栈与目录结构
- 语言与核心依赖：Python 3.11+、pandas、pyarrow、numpy、torch、chronos-forecasting、lightgbm、pyyaml、requests、pytest。
- 固定工程目录：
  ```
  btc_short_term_c3/
  ├── configs/default_15m.yaml
  ├── notebooks/run_on_colab.ipynb   # 薄封装入口，仅负责挂载 Drive、装依赖和调用 scripts
  ├── data/
  │   ├── raw/                       # binance_klines/, binance_oi/, jin10_raw/
  │   └── feature_store/             # master_15m_YYYY-MM.parquet
  ├── src/
  │   ├── ingest/
  │   ├── etl/
  │   ├── chronos_runner/
  │   ├── labeling/
  │   ├── modeling/
  │   └── backtest/
  ├── tests/
  └── scripts/run_pipeline.py
  ```

## 2. 核心时空与模型契约
- K 线周期：默认 `15m`（配置支持切换 `5m`，禁止下探 `1m`）。
- 时序基础模型：默认 `amazon/chronos-3-base` (473M)，配置支持无缝切换 `amazon/chronos-3-small` (156M，适合 T4 免费显卡快速验证)。
- 输入长度 `context_length`：默认 `4096`（必须为 16 的整数倍，对齐 `patch_size=16`；支持 `2048` 消融）。
- 预测长度 `prediction_length`：`16`（`15m` 下对应未来 4 小时，`5m` 下对应 80 分钟）。
- 实时文本引导 `text`：**强制关闭**（避免秒级 LLM 延迟以及与 `max`/`min` 聚合头接口互斥）。

## 3. Google Colab 运行环境强制适配规范
本项目在本地/云端编写代码，上传至 Google Colab（T4 15GB 或 L4/A100）执行离线回测，请强制遵守：
1. **绕开美区 API 封锁与 30 天 OI 限制**：`src/ingest/binance_ingest.py` 获取历史回测数据时，**优先从 `https://data.binance.vision/` 下载官方归档压缩包**（永续/现货 K 线、fundingRate 及 `metrics` 目录下的 5 分钟级历史 OI），不依赖受美区 IP 451 限制且仅限 30 天的 REST API。
2. **金十数据离线导入与优雅降级**：金十数据采用“本地采集后上传至 Drive，离线导入 Parquet/JSONL”模式；若目录中无金十文件，系统必须自动降级填充默认安全值并跳过 Exp 4，不阻断 Exp 1～Exp 3 运行。
3. **路径统一指向 Google Drive**：所有数据、Checkpoint 与报告输出根目录通过 `configs/default_15m.yaml` 中的 `base_dir` 统一控制，方便一键指向 `/content/drive/MyDrive/btc_short_term_c3`。
4. **显存与精度自适应 + 断点续跑**：Chronos-3 推理自动检测 `torch.cuda.is_bf16_supported()`，支持时用 `bfloat16`（L4/A100），T4 显卡自动切 `float16`；按 `batch_size` 分批推理，每完成固定步数（如 500 样本或 1 个月）立即向 `base_dir` 写入 Parquet Checkpoint，Colab 断连重启后自动跳过已完成区间。
5. **薄封装 Notebook**：`notebooks/run_on_colab.ipynb` 只负责挂载 Drive、安装依赖、检查 GPU 型号和调用 `scripts/run_pipeline.py`，严禁将核心业务逻辑写进 Notebook 单元格。

## 4. 四条不可违反的防泄露铁律（所有代码与测试必须强制校验）
1. 闭区间时间戳对齐：第 `t` 行（以 K 线收盘 UTC 时间戳为主键）只能包含在 `<= t` 时刻已彻底闭合的数据；交易开仓永远在 `t+1` 根 K 线的 `open`（叠加滑点）撮合，严禁用第 `t` 根 `close` 成交。
2. 金十日程与公布值物理拆表：财经日历必须分离 `event_time`（预定发布时间）与 `published_at`（实际落地时间）。事前倒计时列按 `event_time` 计算；实际公布值与预期差 `macro_surprise_z` 只能关联到 `timestamp > published_at` 之后的下一根 K 线。
3. 缺失值处理红线：跨源缺口或交易所维护断档，仅允许有限前向填充 `ffill`，严禁 `bfill` 或双边插值 `interpolate`。
4. 滚动标准化红线：所有 Z-score、分位数排名与极值距离必须基于过去固定窗口滚动计算，严禁使用全表均值/方差。

## 5. 协作规则
- 每次只开发当前指定的 Phase，不要跨阶段提前堆砌未要求的代码。
- 每个 Phase 必须附带对应的 `pytest` 单元测试与验收脚本，运行通过并输出验收摘要后，等待确认再进入下一阶段。
- 所有超参数、路径、费率与阈值全部集中到 `configs/default_15m.yaml`，禁止在代码中硬编码。
