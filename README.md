# BTC Eagle 3x Live Radar (熬鹰双引擎 3倍杠杆实时云端雷达)

经过 28 个月（含 16 个月完全未参与调参的样本外盲测，共 118 笔交易）严格防泄露验证的 BTC 永续合约跨市场双引擎监控系统，通过 **GitHub Actions 每 30 分钟** 自动巡检并推送至个人微信 / 企业微信。

## 核心逻辑
- **引擎 S1（纳指 + NVDA/TSLA 4H 异动滞后狙击 + 纳指 24H 防接盘滤网）**：28 个月胜率 `63.8%`，PF `2.49`，3x 最大回撤 `-12.87%`（触发直接市价进场，24H 时间止盈）。
- **引擎 S4（4H 唐奇安 40/20 突破 + 日线 EMA50 顺大势 + 稳定币增速过滤）**：配合 Maker 0.35% 回踩挂单与 `+1.5 ATR` 减半保本。
- **华尔街见闻红字快讯 30 分钟熔断器**：重磅宏观/加密红字快讯发布后 30 分钟内自动冻结新开仓，规避上下插针双杀。

## 微信推送绑定（任选其一，只需 1 分钟）

进入本仓库网页 **`Settings` → `Secrets and variables` → `Actions` → `New repository secret`**，添加以下任意一个 Secret 即可：

| 微信渠道 | Secret 名称（必填一致） | 获取方式 |
| :--- | :--- | :--- |
| **PushPlus（最推荐，直接推个人微信）** | `PUSHPLUS_TOKEN` | 微信扫码登录 `https://www.pushplus.plus/` 复制你的 Token |
| **Server酱（方糖微信推送）** | `SERVERCHAN_SENDKEY` | 微信登录 `https://sct.ftqq.com/` 复制你的 SendKey |
| **企业微信群机器人** | `WECOM_WEBHOOK_URL` | 企业微信群添加群机器人，复制完整 Webhook URL |

## 测试推送与查看实时报告
1. 配置好 Secret 后，点击仓库顶部 **`Actions` → `BTC Eagle 3x Live Radar` → `Run workflow`**（默认勾选强制推送测试）；
2. 约 15 秒后你的手机微信就会收到第一张实时行情与信号卡片，点进该次运行页面的 **Summary** 也可随时查看网页版完整面板。
