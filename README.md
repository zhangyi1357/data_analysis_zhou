# Game Review Pipeline (DeepSeek)

用于处理游戏商店评论 Excel，完成英文筛选、三维度归类（input_ux/onboarding/reward）、统计聚合与洞察生成。

## 1. 安装

```bash
python3 -m pip install -r requirements.txt
```

## 2. 环境变量

```bash
export DEEPSEEK_API_KEY="your_key"
export DEEPSEEK_BASE_URL="https://api.deepseek.com"  # 可选
```

## 3. 运行全流程

```bash
python3 -m pipeline.main run \
  --input-dir . \
  --output-dir outputs \
  --start-date 2021-01-01 \
  --end-date 2025-12-31
```

无 API 调试：

```bash
python3 -m pipeline.main run --input-dir . --output-dir outputs --skip-api
```

## 4. QA 复核评分

先人工填写 `outputs/qa_sample.csv` 中 `human_is_*` 列，再运行：

```bash
python3 -m pipeline.main qa-score \
  --qa-labeled-file outputs/qa_sample.csv \
  --output outputs/qa_score.json
```

## 5. 关键输出

- `outputs/cleaned_reviews.csv`
- `outputs/classified_reviews.csv`
- `outputs/agg_overall.csv`
- `outputs/agg_by_game.csv`
- `outputs/agg_by_platform.csv`
- `outputs/insights_overall.json`
- `outputs/insights_by_game.json`
- `outputs/insights_by_platform.json`
- `outputs/qa_sample.csv`
- `outputs/run_report.json`

## 6. 默认策略

- 时间窗口：`2021-01-01` 到 `2025-12-31`（含边界）
- 英文过滤：`Review Language=en` + 轻量英文文本校验
- 低信息短评剔除：字符数 `<20` 或 token 数 `<4`
- 分类模型：`deepseek-chat`
- 洞察模型：`deepseek-reasoner`
