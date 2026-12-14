# A股舆情低位波段监控看板（山西证券参考版）

全自动化三段式漏斗流水线：**6 大信源单源容错抓取 → 宏观方向提炼 → 前复权量价硬过滤 → 大模型打分 → 15 日追踪与回测 → 静态网页看板 & Webhook 主动推送**。

## 快速上线（4 步）

### 1. 修改 2 处占位链接
打开 `config.json`：
- 把 `profile.watchlist_share_url` 改成你的腾讯文档共享自选表链接；
- 部署完 Netlify 后，把 `webhook_push.dashboard_url` 改成你的看板网址。

### 2. 本地试跑验证
```bash
pip install -r requirements.txt
export LLM_API_KEY="你的API_KEY"
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export LLM_MODEL="gemini-2.5-flash"

# 1) 仅测 6 大信源连通性（不消耗 Token）
python scripts/data_sources.py

# 2) 跑完整流水线（休市日测试请加 FORCE_RUN=1）
FORCE_RUN=1 python scripts/main.py

# 3) 本地预览手机端看板（打开 http://localhost:8000/web/）
python -m http.server 8000
```

### 3. 推送到 GitHub 并配置 Secrets

在 GitHub 仓库的 `Settings -> Secrets and variables -> Actions` 添加：

* 必填：`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`
* 可选：`WEBHOOK_URL`（企业微信或飞书群机器人）、`DASHBOARD_URL`、`VERTICAL_RSS_URLS`、`HOTSEARCH_API_BASE`

并在 `Settings -> Actions -> General -> Workflow permissions` 勾选 **Read and write permissions**，然后去 `Actions` 页面手动点一次 **Run workflow** 测试。

### 4. 关联 Netlify 一键托管

直接在 Netlify 导入该 GitHub 仓库即可，项目根目录已内置 `netlify.toml`，会自动执行构建与发布，无需手填 Build command。

## 管理“人工复核精选”池

```bash
# 添加标的到 Tab 3（人工精选）
python scripts/curate.py add 600519 "官媒定调+贴近20日线企稳，关注低吸区间"

# 查看列表 / 移除标的
python scripts/curate.py list
python scripts/curate.py remove 600519
```
