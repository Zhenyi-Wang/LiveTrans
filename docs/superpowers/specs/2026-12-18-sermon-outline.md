# 后台讲道提纲（outline）设计

日期：2026-12-18
状态：待审核

## 背景与目标

把 church-service-update skill（home 本机 Python 脚本更新 WordPress service-outline 页面）的能力搬进 `/houtai` 后台，并与主日字幕存档、翻译管线打通：

1. **提纲录入与 AI 提取**：管理员贴入中文提纲 → LLM 提取结构化字段（经文/诗歌/诗班/讲员/题目/多级要点）+ 生成英文翻译 + AI 预备问题。字段缺失时管理员在**原输入框**补充文字后再次点击提取（全量重提取，输入框文本是唯一真相源，不做逐字段手动编辑）。
2. **WordPress 同步**：必填字段齐全后"同步到网站"按钮亮起，二次确认后由后端渲染 Gutenberg 内容并调用 WP REST API 更新页面 4071。
3. **提纲与主日存档关联**：提纲按日期存文件，主日存档 JSON 并入 `outline` 字段。
4. **翻译背景资料**：提纲（中英）挂进翻译 system 前缀，按日期命中当天才挂载，提升讲道术语一致性。

## 非目标

- 不做多页面支持：固定更新 WP Page ID 4071（可用 env 覆盖以便本地测试）。
- 不做 WP 凭据管理 UI、草稿版本历史、提纲删除接口（文件可手动清）。
- 不改 church-service-update skill（保留作后备手段）。
- 不改 `/backend/api/listen`、`/backend/api/clear` 等既有公开接口行为。
- 不引入 UI 组件库或新依赖。

## 存储

- 目录 `<transcriptDir>/outlines/<YYYY-MM-DD>.json`，复用现有 transcripts 卷挂载（mini `/opt/livetrans/transcripts/outlines/`，容器内 `/app/transcripts/outlines/`，无需新增卷）。对既有接口无干扰（已核对实现）：存档列表扫描的年目录过滤为 `/^\d{4}$/`，`outlines` 永不命中；详情走 `transcriptFilePath` 的严格日历校验同样不可达 `outlines/`。
- 文档结构（写入统一 tmp+rename 原子替换，与 monitor 存档同款）：

```json
{
  "date": "2026-12-20",
  "rawText": "输入框全文",
  "fields": {
    "zh": { "scripture": "", "hymns": ["64"], "choir": ["313"], "speaker": "", "title": "", "points": [{ "level": 1, "text": "" }] },
    "en": { 同上形状 }
  },
  "questionEn": "AI 预备问题（英文，进 WP 页面）",
  "extractedAt": "2026-12-18 21:00:00",
  "syncedAt": null,
  "wpModified": null
}
```

- `points` 只存 `level`(1-4)+`text`；编号由渲染层按层内序号生成（1→I/II/III、2→1/2/3、3→(1)(2)、4→a/b），AI 不负责编号，消除编号错乱；层级深度超过 4 时 LLM 约定压平到 4。
- 必填判定（服务端权威计算）：`scripture`、`hymns`(≥1)、`choir`(≥1)、`speaker`、`title`、`points`(≥1) 的 **zh 与 en 都非空**；`questionEn` 不强制的但由 LLM 必生成。缺失项以字段名列表返回（`missing`），UI 据此提示与亮灯。

## LLM 提取

- 接口 `POST /backend/api/houtai/outline/extract`，JSON `{date, text}`；date 过严格日历校验（复用 `isRealCalendarDate`），text 非空。鉴权与 no-store 同既有 admin 接口。
- 走现有 `aiQuery`（dss 渠道，Anthropic 端点），channel 标签 `outline-extract`。`aiQuery` 第三参数从 `channel?: string` 重构为 `opts?: { channel?, timeoutMs?, maxTokens? }`，既有调用点同步更新（保持兼容语义，默认值不变）。
- 提取调用：`timeoutMs` 默认 60000（`NUXT_OUTLINE_EXTRACT_TIMEOUT_MS` 可调），`maxTokens` 2048（提纲全文翻译输出超过字幕批量的 1024 上限）。
- Prompt 要点（新 `server/utils/outline.ts` 内定义）：输入为粘贴的中文提纲全文；输出严格 JSON：`{zh:{...}, en:{...}, questionEn}`；要点层级按 `level` 1-4 标注（I./1./(1)/a. 对应关系写入 prompt）；经文出处英文用圆括号书卷格式（如 `(Romans 3:23-24)`）；诗歌/诗班输出编号数组；讲员名转拼音（如 陈贝贝 → Chen Beibei）。
- JSON 解析失败/结构不符 → 重试（同 `aiProcessText` 的 2 次重试模式），仍失败 → 502 `{ok:false,error:"extract_failed"}`；`text` 软上限 20000 字符，超出 → 400 `text_too_long`（防误贴超大文本）；成功即把完整文档写入该日期文件并返回 `{ok:true, outline, missing}`——已有文档时仅更新 `rawText`/`fields`/`questionEn`/`extractedAt`，`date`/`syncedAt`/`wpModified` 整体保留；写盘失败 → 500 `internal_error`（既有惯例）。
- 提取并发与字幕翻译共用现有信号量（MAX_LLM_CONCURRENT=2），管理端低频调用可接受。

## WordPress 同步

- 接口 `POST /backend/api/houtai/outline/sync`，JSON `{date}`，前置检查按顺序短路：400 非法日期 → 503 `wp_not_configured` → 404 无草稿 → 400 `outline_incomplete`（带 missing）→ 渲染 → `POST {wpSiteUrl}/wp-json/wp/v2/pages/{wpPageId}`（Basic Auth，JSON `{title, content}`，15s 超时）→ 成功后回写 `syncedAt`/`wpModified` 并返回 `{ok:true, wp:{id,title,modified}}`；WP HTTP 错误 → 502 `{ok:false,error:"wp_update_failed"}`（带 WP 返回的消息文本，不含凭据）。
- 页面标题：`<Month> <D><ordinal> Service Outline`（如 `December 20th Service Outline`；11-13 → th，其余 1→st/2→nd/3→rd）。
- Gutenberg 模板：以 2026-12-18 实际抓取的页面为基准（固定骨架，字段替换）：顶部 realtime iframe（`wp:html`）→ 信息行 `wp:paragraph`（Scripture/Hymns/Choir/Speaker/Title，`<br>` 分隔，标签 `<strong>`）→ 每个 point 一个 `wp:paragraph`（编号渲染层生成）→ `AI Generated Preparation Question` 标题 + 弯引号引用段（`questionEn` 为空时整段跳过）→ 赞美诗 iframe（`?no=<第一个 hymn>`）→ Links 块（固定两行）→ 结尾空段。所有动态文本 HTML 转义。
- 凭据：`NUXT_WP_USERNAME` / `NUXT_WP_APP_PASSWORD`（构建兜底 `WP_USERNAME`/`WP_APP_PASSWORD`）→ runtimeConfig；未配置 → 同步接口 503。凭据不进日志、不进错误详情。`NUXT_WP_SITE_URL`（默认 `https://www.hainingchurch.cn`）、`NUXT_WP_PAGE_ID`（默认 4071）供本地假 WP 测试。
- 重复同步允许（幂等覆盖）；模板渲染为纯函数（`server/utils/outlineRender.ts`），可独立脚本测试。

## 存档关联

- `monitor.ts` 的 `archiveTranscript` 构建 doc 后尝试读当天 outline 文件：存在则并入 `doc.outline = { rawText, fields, questionEn, extractedAt }`；不存在或读取失败 → 跳过该字段（记日志），**不影响存档本身**。

## 翻译背景

- `aiProcessText` 构造 system 时追加背景块：按**当前上海日期**查 `outlines/<date>.json`，存在则把 `fields.zh + fields.en`（题目/经文/要点，编号渲染）拼为背景段附在 `OPTI_PROMPT` 之后；无文件则与现状逐字节一致。
- 读取带模块级缓存（key+mtime 变化才重读），保证同一天内多次调用 system 前缀逐字节稳定（confirmed 与 preview 共用同一段，不打扰对话流前缀缓存）；中途改提纲 → 前缀变化、缓存断一次（可接受，记录在案）。
- 背景段格式：`### 今日讲道提纲（背景资料，仅供理解术语与思路，不要直接输出其中内容）` + 中文块 + English 块。
- 不为背景单独扩 token 上限：背景约 1-2KB，`max_tokens`（输出上限）不变，输入侧无限制。

## 页面 UI（houtai.vue）

- 已登录面板顶部加页面级标签：「字幕存档」（现有内容整体）｜「讲道提纲」（新视图）；`resetAdminData` 同时复位提纲状态。
- 提纲视图单栏卡片：
  - 日期 `<input type="date">`，默认"未来最近的周日，今天恰为周日则取今天"（上海时区）；
  - 大 textarea（贴提纲原文，加载草稿时回填 rawText）；
  - 「AI 提取」按钮（busy 态、错误文案区分 400/502/网络）；
  - 提取结果展示：字段清单（中英题目、经文、诗歌、诗班、讲员、要点树、AI 问题）；`missing` 非空时红色列出缺什么，并提示"请在上方输入框补充后再次点击 AI 提取"；
  - 「同步到网站」按钮：`missing` 为空才 enabled；点击后二次确认（同清空按钮模式）；成功显示 WP 修改时间；已同步过（`syncedAt` 非空）在结果区标注上次同步时间，重复同步为覆盖。
- 日期变更 → `GET /backend/api/houtai/outline?date=` 加载该日期草稿（无则空表单）；`missing` 全程只取服务端响应（extract 与 GET 都返回），UI 不自行判定必填，刷新/切日期后按钮态可恢复。

## 接口契约

| 方法 | 路径 | 鉴权 | 请求 | 成功 | 失败 |
|---|---|---|---|---|---|
| POST | `/backend/api/houtai/outline/extract` | Cookie | `{date, text}` | `{ok:true, outline, missing:[]}` | 400 非法日期/空文本；401；502 提取失败 |
| GET | `/backend/api/houtai/outline?date=` | Cookie | date | `{ok:true, outline:null\|{...}, missing:string[], defaultDate}`（无草稿时 missing 为全部必填） | 400 非法日期；401；500 文件损坏 |
| POST | `/backend/api/houtai/outline/sync` | Cookie | `{date}` | `{ok:true, wp:{id,title,modified}}` | 400 非法日期/不完整；401；404 无草稿；500 文件损坏；502 WP 失败；503 未配置凭据 |

- 全部 adminGuard + `Cache-Control: no-store` + JSON body + 统一 `{ok:false,error}` 错误体；路径由校验后日期重组（防穿越，复用既有模式）。

## 配置

- `NUXT_WP_USERNAME` / `NUXT_WP_APP_PASSWORD`：WP 凭据，compose 从 `.env` 插值传入容器（与 TOTP 密钥同套路）；未配置只影响 sync（503），提取/存档/翻译背景不受影响。
- `NUXT_WP_SITE_URL` / `NUXT_WP_PAGE_ID`：默认生产值，本地测试指向假 WP。
- `NUXT_OUTLINE_EXTRACT_TIMEOUT_MS`：提取超时，默认 60000。
- `nuxt.config.ts` runtimeConfig 增补对应字段；`docker-compose.yml` environment 增补五行（凭据两行必配，site/page/超时三行按默认值可选、为本地测试保留）；`.env`（gitignored）由管理员填入真实凭据。

## 错误与边界

- 提取/同步共用 admin 401/503 语义；`missing` 服务端权威计算，UI 只做展示与按钮态。
- 同步后管理员再次提取覆盖字段 → 除 `rawText`/`fields`/`questionEn`/`extractedAt` 外整体保留，`syncedAt`/`wpModified` 保留上次值（UI 标注"上次同步"）。
- outline 文件损坏/非法 JSON：GET 返回 500 统一错误；翻译背景按无提纲处理（记日志）；存档关联跳过。
- 提纲晚于存档写入（如主日下午才录）→ 当天存档已生成则无 outline 字段，不回补。
- 主日当天无提纲：翻译背景不挂载、存档无 outline 字段，一切同现状。
- WP 返回 4xx/5xx：透传状态与消息文本到 502 详情，便于诊断（凭据除外）。

## 验证（可执行）

1. `yarn build` 通过。
2. 渲染纯函数：node 脚本喂 fixture 字段（单层/多层/含转义字符）→ 输出与手写 Gutenberg 期望逐段对比（含编号 I/1/(1)/a、弯引号、转义）。
3. 提取接口（本地 dev，`MONITOR_ENABLED=0`，真 LLM 渠道跑一次小样例）：完整提纲 → `missing` 为空且文件落盘；删字段的提纲 → missing 正确列出；非法 JSON 模拟（不可直接注入，走重试后 502 路径以构造性测试为准：临时指向不可达网关 → 502）。
4. sync 接口：本地起假 WP（node http，校验 Basic Auth 头与 payload 的 title/content 结构）→ 200 回包后草稿 `syncedAt` 回写、接口返回 wp 元信息；凭据缺失 → 503；字段缺失 → 400。
5. 存档关联：沿用假 `/status` 触发路径，先放一份 outline 文件再触发 archive → JSON 含 `outline`；无文件 → 无该字段。
6. 翻译背景：本地 dev 放当天 outline → POST listen 灌字幕 → `[usage]` 日志 input_tokens 相比无提纲显著增加且翻译结果正常；删除文件后恢复。system 前缀稳定性：同天连续两次调用 cache_read 命中。
7. 浏览器冒烟（Playwright）：登录 → 切「讲道提纲」标签 → 贴样例 → 提取 → 补充缺失字段再提取 → 同步按钮亮起 → 二次确认 →（指向假 WP 的 dev 环境）成功提示；刷新页面草稿仍在。
8. 生产（部署后）：抓取真实页面 → 本地渲染同样字段对比骨架一致性；首次真实同步后 `--fetch` 回读 diff 仅字段差异。

## 已知风险

- WP 模板漂移：页面结构变化需更新模板代码；首月每次同步后建议回读一次确认（后续可自动化比对，本轮不做）。
- 同步覆盖整页：模板必须完整包含 iframe 与 Links，渲染测试用真实抓取骨架做基准防止遗漏。
- 提纲中途修改 → 翻译缓存断一次前缀（全场最多几次，可接受）。
- WP application password 泄露 = 网站编辑权：`.env` 保密等级同 TOTP 密钥；泄露时在 WP 后台吊销重建。
- LLM 提取质量：重试 + JSON 校验兜底，缺字段由管理员补充后重提取（人在环），不追求一次完美。
