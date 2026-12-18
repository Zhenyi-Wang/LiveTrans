# 后台讲道提纲（outline）实施计划

日期：2026-12-18
Spec：[2026-12-18-sermon-outline.md](../specs/2026-12-18-sermon-outline.md)
模板基准：[2026-12-18-wp-page-skeleton.txt](../specs/2026-12-18-wp-page-skeleton.txt)

## Global Constraints

- 不引入新依赖；遵循既有 Nitro/TS 风格（无 lint 工具链，预检 = `yarn build` + 实测）。
- 任务内一律不提交；plan 无 commit 步骤。
- 凭据（TOTP/WP）不打印、不进日志、不进错误详情、不进提交；`.env` 只存 gitignored。
- admin 路由统一模式：`adminGuard(event)`（`~/server/utils/adminAuth`）→ `setResponseHeader(event,'Cache-Control','no-store')` → try/catch → 500 `{ok:false,error:'internal_error'}`（参照 `transcripts.get.ts`）。
- 预期错误统一 `setResponseStatus + {ok:false,error}`，不抛 H3 默认错误页。
- 日期校验一律先 `isRealCalendarDate`（复用 `server/utils/transcripts.ts`），路径由校验后日期重组。
- 本地 dev 启动约定：`MONITOR_ENABLED=0` + 内联 `NUXT_ADMIN_TOTP_SECRET=<测试值>`（进程环境覆盖 `.env` 的生产密钥）；真实 LLM 凭据来自 `.env` 本身（提取测试会真实调用，量级=个位数请求）。
- 测试产物（临时脚本/假 WP 服务/捆绑 js）一律放 `$CLAUDE_JOB_DIR/tmp`（= `/home/zhenyi/.claude/jobs/a1c2ffff/tmp`），不入仓库；唯一的仓库内测试文件是 Task 1 的 `frontend/scripts/test-outline-render.ts`（渲染回归测试，随功能提交）。
- dev 测试产生的 `frontend/transcripts/outlines/<测试日期>.json` 与存档测试产物，验证后删除。

## Interfaces（跨任务引用，全部一次定义）

```ts
// server/utils/outline.ts
export interface OutlinePoint { level: number; text: string }        // level 1..4
export interface OutlineFields {
  scripture: string; hymns: string[]; choir: string[]
  speaker: string; title: string; points: OutlinePoint[]
}
export interface OutlineDoc {
  date: string                    // YYYY-MM-DD
  rawText: string
  fields: { zh: OutlineFields; en: OutlineFields }
  questionEn: string
  extractedAt: string             // 'YYYY-MM-DD HH:mm:ss' 上海
  syncedAt: string | null
  wpModified: string | null
}
export const REQUIRED_FIELDS = ['scripture','hymns','choir','speaker','title','points'] as const
export function outlineFilePath(date: string): string              // <transcriptRoot>/outlines/<date>.json；date 先过 isRealCalendarDate，非法抛错
export function shanghaiDateKey(now?: number): string              // 'YYYY-MM-DD' 上海（+8 偏移，同 monitor 口径）
export function shanghaiStamp(now?: number): string                // 'YYYY-MM-DD HH:mm:ss' 上海
export function nextSundayDate(now?: number): string               // 未来最近周日（今天=周日则今天），上海口径
export async function readOutlineDoc(date: string): Promise<OutlineDoc | null>  // ENOENT→null；其他读取/解析错误→throw（调用方映射 500）
export async function writeOutlineDoc(doc: OutlineDoc): Promise<void>           // mkdir -p + tmp + rename 原子写
export function computeMissing(doc: OutlineDoc): string[]          // REQUIRED_FIELDS 顺序；zh 或 en 任一为空/空数组/points.length===0 即缺失
export async function extractOutline(text: string, timeoutMs: number, maxTokens: number):
  Promise<{ zh: OutlineFields; en: OutlineFields; questionEn: string }>          // aiQuery('outline-extract')，JSON 解析+校验+钳位，失败重试 2 次后 throw
export async function getOutlineBackground(dateKey: string): Promise<string>    // 无文件/损坏→''（负结果按 mtime 缓存防日志刷屏）；有→OPTI_PROMPT 追加块
export const EMPTY_FIELDS: OutlineFields                                        // 全空字段（GET 无草稿时的展示兜底）

// server/utils/outlineRender.ts（纯函数，无 Nitro 依赖）
export function escapeHtml(s: string): string                      // & < > " '
export function ordinalSuffix(n: number): string                   // 11-13→th；其余 1→st/2→nd/3→rd/n→th
export function wpOutlineTitle(date: string): string               // 'December 20th Service Outline'
export function romanNumeral(n: number): string                    // 1..3999 标准算法
export function letterIndex(n: number): string                     // 1→a..26→z，27→aa（级联）
export function renderPointsLines(points: OutlinePoint[], html: boolean): string[]
  // 逐层运行计数：L1→I./II./III.（romanNumeral），L2→1./2.（层内序号），L3→(1)(2)，L4→a./b.
  // 计数器随上层序号变化复位；html=true 时编号+文本过 escapeHtml
export function renderOutlineGutenberg(doc: OutlineDoc): string    // 固定骨架（见 Task 1），questionEn 空→整段跳过
```

`aiQuery` 第三参数（Task 2 重构）：

```ts
// server/utils/ai.ts
export interface AiQueryOpts { channel?: string; timeoutMs?: number; maxTokens?: number }
export async function aiQuery(prompt: string, messages: ChatMessage[], opts: AiQueryOpts = {}): Promise<string>
// timeoutMs 缺省→config.llmTimeoutMs（钳位逻辑不变）；maxTokens 缺省→1024；唯一既有调用点 aiProcessText 内改为传 { channel: params.channel }
```

## Task 1：渲染与存储纯层 + 渲染回归测试

**文件**：新建 `frontend/server/utils/outline.ts`、`frontend/server/utils/outlineRender.ts`、`frontend/scripts/test-outline-render.ts`。

**决策**：

- `renderOutlineGutenberg` 输出（`\n\n` 分段，与 skeleton 逐段一致；`{}` 为替换点）：
  1. `<!-- wp:html -->\n<iframe src="https://realtime.hainingchurch.cn/" style="width:100%; height:500px; border-radius: 8px; box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);"></iframe>\n<!-- /wp:html -->`
  2. 信息行：`<!-- wp:paragraph -->\n<p><strong>Scripture:</strong> {en.scripture}<br><strong>Hymns:</strong> {hymns.join(', ')}<br><strong>Choir:</strong> {choir.join(', ')}<br><strong>Speaker:</strong> {en.speaker}<br><strong>Title:</strong> {en.title}</p>\n<!-- /wp:paragraph -->`（五个值全 escapeHtml）
  3. 每个 point 一段：`<!-- wp:paragraph -->\n<p>{编号} {escapeHtml(text)}</p>\n<!-- /wp:paragraph -->`
  4. `questionEn.trim()` 非空时：`<p><em><strong>AI Generated Preparation Question: </strong></em></p>` 段 + `<p>“{escapeHtml(questionEn)}”</p>` 段（字面弯引号 “ ”）；为空整段跳过
  5. `<!-- wp:html -->\n<iframe src="https://www.hainingchurch.cn/public-access/hymnal/?no={en.hymns[0]}" style="width:100%; height:600px; border-radius: 8px; box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);"></iframe>\n<!-- /wp:html -->`
  6. Links 段（顺序按 skeleton：标题段在前）`<p><strong><em>Links</em></strong></p>` + `<ul>` 固定两行 `<li>`（href/target/data-id 与 skeleton 一致）`</ul>`
  7. 结尾空段 `<!-- wp:paragraph -->\n<p></p>\n<!-- /wp:paragraph -->`
- `outline.ts` 顶层不调用 `useRuntimeConfig`（只在函数体内经 `transcriptRoot()` 间接使用），保证 esbuild bundle 在纯 node 下可加载。
- `extractOutline` 的校验钳位：points 每项 `{level: 1..4 整数钳位, text trim 非空}`，丢弃空文本项，上限 100 项；hymns/choir 逐项 trim 丢空；字符串字段 trim。校验失败（非对象/缺顶层键）→ throw 触发重试。
- EXTRACT_PROMPT 决策要点（完整文本实现时写在 outline.ts）：输入=粘贴全文；输出=严格 JSON `{"zh":{...},"en":{...},"questionEn":"..."}`，字段形状逐字写明；缺失字段返回空串/空数组、**不得编造**；层级映射 I/II/III→1、1/2/3→2、(1)(2)→3、a/b→4，只收带明确编号的行；zh.scripture 保留中文书卷格式，en.scripture 用英文书卷圆括号引用惯例（如 `(Romans 3:23-24)`，多段 `;` 分隔）；en.speaker 转拼音（陈贝贝→Chen Beibei）；questionEn=与提纲主题相关的发人深省英文问题；JSON 解析用 `\{[\s\S]*\}` 首个匹配（同 aiProcessText 模式）。

**测试**（`scripts/test-outline-render.ts`，断言含具体期望值，进程退出码=通过与否）：

- `wpOutlineTitle('2026-12-20')==='December 20th Service Outline'`；`('2026-12-11')→…11th`、`('2026-12-12')→…12th`、`('2026-12-13')→…13th`、`('2027-01-02')→'January 2nd Service Outline'`
- `ordinalSuffix(11)==='th'`、`(21)==='st'`、`(22)==='nd'`、`(23)==='rd'`、`(24)==='th'`
- `escapeHtml('<a & "b">')==='&lt;a &amp; &quot;b&quot;&gt;'`
- 多层 points `[L1,L2,L2,L3,L4,L4,L3,L2,L1,L2]` → `renderPointsLines` 首列依次 `I.` `1.` `2.` `(1)` `a.` `b.` `(2)` `3.` `II.` `1.`
- `renderOutlineGutenberg(完整 fixture)`：包含与 skeleton 逐字一致的 realtime iframe 行、hymnal iframe 行（`?no=64`）、Links 两行、`<strong>Scripture:</strong>` 信息行、`AI Generated Preparation Question` 段、字面 `“` 弯引号、编号段 `<p>I. Confirm Justification</p>`
- `renderOutlineGutenberg(questionEn:'' 的 fixture)`：输出不含 `AI Generated Preparation Question`
- `computeMissing`：完整 fixture→`[]`；zh.title 置空→`['title']`；en.hymns 置空（zh 有）→`['hymns']`；points 空数组→`['points']`
- `nextSundayDate`（传固定 now）：`Date.parse('2026-12-18T12:00:00+08:00')`（周五）→`'2026-12-20'`；`2026-12-20`（周日）→`'2026-12-20'`；`2026-12-19`（周六）→`'2026-12-20'`；`2026-12-21`（周一）→`'2026-12-27'`
- `shanghaiDateKey(Date.parse('2026-12-18T17:00:00Z'))==='2026-12-19'`（UTC 17 点 = 上海次日）

**验证命令**（预期输出 `ALL TESTS PASSED`，失败断言打印差异并退出码 1）：

```bash
cd /home/zhenyi/ownprojects/livetrans/frontend && ./node_modules/.bin/esbuild scripts/test-outline-render.ts --bundle --platform=node --format=cjs --outfile=/home/zhenyi/.claude/jobs/a1c2ffff/tmp/test-outline-render.cjs && node /home/zhenyi/.claude/jobs/a1c2ffff/tmp/test-outline-render.cjs
```

## Task 2：aiQuery 参数重构 + LLM 提取 + extract 接口

**文件**：改 `frontend/server/utils/ai.ts`、`frontend/nuxt.config.ts`（本任务即声明 `outlineExtractTimeoutMs`，保证会话 B 的 NUXT_ 覆盖真实生效）；`outline.ts` 增 `extractOutline`/`EXTRACT_PROMPT`；新建 `frontend/server/routes/backend/api/houtai/outline/extract.post.ts`。

**决策**：

- `aiQuery` 签名改 opts 对象（见 Interfaces）；`aiProcessText` 内调用点同步更新，行为不变（既有 `[usage]` 日志字段不动）。
- extract 路由流程：guard → no-store → JSON body（复用 login 的 media-type 校验模式：非 `application/json` → 400 `invalid_body`）→ `date` 日历校验（400 `invalid_date`）→ `text` 非空字符串（400 `invalid_body`）→ `text.length > 20000`（400 `text_too_long`）→ `extractOutline(text, rc.outlineExtractTimeoutMs, 2048)`（catch → 502 `extract_failed`）→ 读已有文档（读失败视为无既有文档，console.warn）→ 合并 `syncedAt`/`wpModified` 保留、`extractedAt=shanghaiStamp()` → `writeOutlineDoc`（catch → 500）→ 返回 `{ok:true, outline, missing}`。
- extract 路由放子目录 `outline/` 下，Nitro 文件路由自动生效。

**验证命令**（dev 会话 A，工作目录 `frontend`，环境内联覆盖）：

```bash
cd /home/zhenyi/ownprojects/livetrans/frontend
MONITOR_ENABLED=0 NUXT_ADMIN_TOTP_SECRET=JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP yarn dev > /home/zhenyi/.claude/jobs/a1c2ffff/tmp/devA.log 2>&1 &
# 就绪判定：轮询 curl -s localhost:3000/backend/api/houtai/session 返回 JSON ok:true（端口通≠就绪，历史坑）
# 1) node 脚本按测试密钥生成当前 TOTP → curl 登录拿 Cookie（命令细节实现时定，等价既有验证模式）
# 2) 完整样例提取: curl -b cookie -H 'Content-Type: application/json' -d @full-sample.json .../outline/extract
#    期望 {"ok":true,...,"missing":[]}，且 frontend/transcripts/outlines/<样例日期>.json 存在、zh/en/questionEn 齐全
# 3) 删去 speaker 的样例 → missing 含 "speaker"；同一文件 syncedAt 仍 null、rawText 为第二次文本
# 4) text 超 20000 字符 → 400 {"error":"text_too_long"}；date=2026-02-30 → 400 invalid_date
# 5) 非 JSON Content-Type（-d 'a=1' urlencoded）→ 400 invalid_body
# 会话 B（提取失败路径）: NUXT_OPENAI_BASE_URL=http://127.0.0.1:1 NUXT_OUTLINE_EXTRACT_TIMEOUT_MS=2000 其余同 A
# 6) 提取请求 → 502 {"error":"extract_failed"}
# 清理: 删 dev 会话与 frontend/transcripts/outlines/<样例日期>.json
```

## Task 3：GET outline + WP sync 接口

**文件**：新建 `frontend/server/routes/backend/api/houtai/outline/get.ts`、`frontend/server/routes/backend/api/houtai/outline/sync.post.ts`。

**决策**：

- GET：guard → no-store → `date` 可省略（省略=`nextSundayDate()`）；非法 → 400 `invalid_date` → `readOutlineDoc`（throw → 500 `internal_error`）→ `{ok:true, outline: doc|null, missing: doc?computeMissing(doc):[...REQUIRED_FIELDS], defaultDate: nextSundayDate()}`。
- sync 短路顺序（spec 钉死）：400 非法日期 → 503 `wp_not_configured`（`rc.wpUsername`/`rc.wpAppPassword` 任一空）→ 404 `outline_not_found` → 500（文档损坏）→ 400 `outline_incomplete`（带 `{missing}`）→ 渲染+请求。
- WP 请求：`fetch(\`${rc.wpSiteUrl}/wp-json/wp/v2/pages/${rc.wpPageId}\`, { method:'POST', headers:{Authorization:'Basic '+Buffer.from(\`\${user}:\${pass}\`).toString('base64'),'Content-Type':'application/json'}, body: JSON.stringify({title, content}), signal: AbortSignal.timeout(15000) })`；`resp.ok` → `json.modified`/`json.title?.rendered`；非 ok → 读 body 文本截 500 字符作 `detail` → 502 `wp_update_failed`；fetch 异常/超时 → 502（detail=`e.message`）。
- 同步成功后回写 `syncedAt`/`wpModified`：**写盘失败只 console.error、仍返回 `{ok:true, wp}`**（WP 写入是主效果，标注丢失可接受——有意决策，避免把已成功的同步报成失败）。
- 凭据只进 Authorization 头；日志只记 date/状态码/耗时。

**验证命令**（假 WP 服务 `$CLAUDE_JOB_DIR/tmp/fake-wp.mjs`：127.0.0.1:8699，校验 Basic 头解码=期望值、捕获 body，回 `{id:4071,title:{rendered:<title>},modified:'2026-12-18T20:00:00'}`；可切换拒绝模式回 401）：

```bash
# dev 会话 C: MONITOR_ENABLED=0 NUXT_ADMIN_TOTP_SECRET=<测试值> NUXT_WP_USERNAME=testuser NUXT_WP_APP_PASSWORD=testpass NUXT_WP_SITE_URL=http://127.0.0.1:8699 NUXT_WP_PAGE_ID=4071 yarn dev
# 1) 造草稿文件（Task 2 的完整样例）→ sync → {"ok":true,"wp":{"id":4071,...,"modified":"2026-12-18T20:00:00"}}；假 WP 收到的 content 含 realtime iframe 与 "I. "；文件 syncedAt 非空
# 2) 再 sync 一次（幂等覆盖）→ ok；syncedAt 更新
# 3) 缺 speaker 的草稿 → 400 {"error":"outline_incomplete","missing":["speaker"]}
# 4) 无草稿日期 → 404 outline_not_found；date=2026-13-99 → 400 invalid_date
# 5) 假 WP 切 401 模式 → 502 wp_update_failed（detail 含 "401"）；文件 syncedAt 不变
# 6) 不带 NUXT_WP_* 重启 → sync → 503 wp_not_configured
# 7) 手工写损坏 JSON → GET → 500；sync → 500
# 8) GET 正常路径：有草稿→doc+missing；无草稿（新日期）→ outline:null + missing 全集 + defaultDate=未来最近周日
# 9) 存档列表回归：curl transcripts 列表 → items 不含 outlines 内容（outlines/ 目录存在时列表仍正常）
# 清理: 假 WP 进程、dev 会话、测试草稿与同步产物
```

## Task 4：存档并入 outline + 翻译背景挂载

**文件**：改 `frontend/server/utils/monitor.ts`（archiveTranscript）、`frontend/server/utils/ai.ts`（aiProcessText 的 system）、`outline.ts` 增 `getOutlineBackground`。

**决策**：

- archiveTranscript 在构建 `doc` 之后、写盘之前：`try { const o = await readOutlineDoc(dateKey); if (o) doc.outline = { rawText: o.rawText, fields: o.fields, questionEn: o.questionEn, extractedAt: o.extractedAt } } catch { log('[字幕存档] 提纲读取失败，跳过 outline 字段') }`；doc 字面量补显式类型标注（内联对象类型含 `outline?: { rawText: string; fields: OutlineDoc['fields']; questionEn: string; extractedAt: string }`），不用 any 断言。
- aiProcessText：`const system = OPTI_PROMPT + await getOutlineBackground(shanghaiDateKey())`，`aiQuery(system, ...)`；背景块格式：`"\n\n### 今日讲道提纲（背景资料，仅供理解术语与思路，不要直接输出其中内容）\n【中文】\n题目：…\n经文：…\n<renderPointsLines(points, false) 逐行>\n【English】\nTitle: …\n…"`（zh/en 都带；confirmed 与 preview 同源同字节）。
- `getOutlineBackground` 缓存：`let bgCache: { key: string; mtimeMs: number; block: string } | null`；`stat` mtime 与 key 任一变化才重读；ENOENT → 返回 ''（每调用一次 stat，无负缓存）；解析失败 → 缓存空块（按 mtime）+ console.warn 一次。

**验证命令**（dev 会话 D + 假 /status，沿用既有存档测试模式）：

```bash
# dev 会话 D: MONITOR_ENABLED=0 MONITOR_DRY_RUN=1 MONITOR_TRANSCRIBE_API=http://127.0.0.1:9099/status MONITOR_SERVICE_START=00:01 MONITOR_SERVICE_END=00:02 MONITOR_START_GRACE_SEC=0 MONITOR_END_GRACE_SEC=0 MONITOR_CHECK_INTERVAL_SEC=2 MONITOR_TRANSCRIPT_SAVE_DEADLINE=23:59 NUXT_ADMIN_TOTP_SECRET=<测试值> yarn dev
# 假 status: node $CLAUDE_JOB_DIR/tmp/fake-status.mjs  # 回 {ok:true,uptime_sec:1,stream:{state:'no_stream'},ws:{recording:false}}
# 1) 无提纲基线: POST listen 灌一条 confirmed（curl，等 LLM 返回）→ 记 [usage] 的 in 值 I0
# 2) 放 outlines/<今日上海日期>.json（fixture，题目+两层要点）→ 再灌一条 confirmed → in > I0 + 150（提纲背景生效）；连续两条 → 第二条 cache_read > 0（前缀稳定）
# 3) 改 fixture 文件内容 → 下一条调用 in 再次跳变（mtime 缓存失效生效）
# 4) 删文件 → 再灌 → in 回落 ≈ I0（无残留）
# 5) 存档并入: 保持 2) 的文件, 触发 end 检查窗口（窗口已过+假 status no_stream）→ transcripts/<YYYY>/<MM>/<今日>.json 含 outline 字段（rawText/fields/questionEn/extractedAt 四键）
# 6) 删 outline 文件后触发另一日期存档（改系统日期不可行→以 5) 无文件场景改为: 移走文件+重启 dev+重灌+触发）→ JSON 无 outline 键（可在实现时用 MONITOR_SERVICE_DAYS=all + 改用昨日 fixture 文件名规避跨天，落地方式实现时自定，验收点=有无文件对应有无字段）
# 清理: 假 status、dev 会话、今日 outlines fixture、今日存档 JSON
```

## Task 5：页面 UI + 配置接线 + 文档

**文件**：改 `frontend/pages/houtai.vue`、`frontend/nuxt.config.ts`、`frontend/docker-compose.yml`、`frontend/.env`（本地，不入库）、`CLAUDE.md`、新建 `docs/2026-12-18_后台讲道提纲.md`。

**决策**：

- nuxt.config.ts runtimeConfig 增：`wpUsername: process.env.WP_USERNAME || ""`、`wpAppPassword: process.env.WP_APP_PASSWORD || ""`、`wpSiteUrl: process.env.WP_SITE_URL || "https://www.hainingchurch.cn"`、`wpPageId: process.env.WP_PAGE_ID || "4071"`、`outlineExtractTimeoutMs: Number(process.env.OUTLINE_EXTRACT_TIMEOUT_MS) || 60000`（带注释，风格同现有条目）。
- docker-compose.yml environment 增五行：`NUXT_WP_USERNAME=${WP_USERNAME}`、`NUXT_WP_APP_PASSWORD=${WP_APP_PASSWORD}`、`NUXT_WP_SITE_URL=${WP_SITE_URL:-https://www.hainingchurch.cn}`、`NUXT_WP_PAGE_ID=${WP_PAGE_ID:-4071}`、`NUXT_OUTLINE_EXTRACT_TIMEOUT_MS=${OUTLINE_EXTRACT_TIMEOUT_MS:-60000}`。
- `.env`：用 python 追加 `WP_USERNAME=`/`WP_APP_PASSWORD=`（值取自 `/home/zhenyi/.claude/skills/church-service-update/.config`，脚本只回显长度；追加前确认文件有结尾换行——历史踩坑：无换行会黏行）；其余三变量不写入（compose 有默认值）。
- houtai.vue：
  - `mainTab: ref<'archive'|'outline'>('archive')`；已登录面板顶部标签按钮组；`resetAdminData` 复位全部提纲状态并回 `archive` 标签。
  - 提纲视图（单栏 card）：date input（默认 `outlineDefaultDate`，来自 GET 响应）→ 日期变更触发 `loadOutline(date)`；textarea（`outlineRaw`，回填 `outline.rawText`）；「AI 提取」按钮（busy=extractBusy；错误文案：400→"提纲内容或日期无效"、502→"AI 提取失败，请稍后重试"、无状态码→网络异常文案）；结果展示（中英题目/经文/诗歌/诗班/讲员、要点树带编号——客户端仅展示用的编号生成重复实现 romanNumeral/letterIndex 逻辑、AI 问题原文）；missing 红色列出（`MISSING_LABELS = { scripture:'经文', hymns:'赞美诗', choir:'诗班', speaker:'讲员', title:'题目', points:'讲道要点' }`）+ 提示"请在上方输入框补充后再次点击 AI 提取"；「同步到网站」`:disabled="outlineMissing.length>0"`，二次确认模式（confirmSync ref，同清空按钮交互），成功 notice 显示 `wp.modified`；`syncedAt` 非空时结果区标注"上次同步：<syncedAt>"。
  - 登录成功路径（`loadList()` 调用点旁）并行 `loadOutline()`（无 date → 服务端 defaultDate）；401/503 走既有 `handleAuthFailure`。
  - 客户端展示级编号函数与服务端逻辑形式一致但独立实现（display-only，不 import 服务端模块，保持页面自包含）。
- 文档：`docs/2026-12-18_后台讲道提纲.md`（概要/文件位置/接口契约/配置/部署/验证记录骨架，风格对齐 `2026-12-13_后台页面.md`；验证记录留"首次真实同步后 `--fetch` 回读 diff"待办钩子，属部署后动作）；`CLAUDE.md` 主日监控小节加提纲一行 + docs 索引行；`docs/2026-12-13_后台页面.md` 文末加一行指路（提纲功能已扩展，详见新文档）。

**验证命令**：

```bash
cd /home/zhenyi/ownprojects/livetrans/frontend && yarn build   # 预期构建成功退出码 0
# Playwright 冒烟（dev 会话 E = 会话 C 同款环境 + 假 WP）:
# 1) /houtai 登录 → 顶部两标签可见；默认 archive 视图，列表/详情正常（回归）
# 2) 切「讲道提纲」→ 日期默认=未来最近周日 → 贴不完整样例 → 提取 → missing 红色列出、同步按钮 disabled
# 3) 输入框末尾补 speaker → 再点提取 → missing 清空、同步按钮亮
# 4) 点同步 → 二次确认 → 成功 notice 含 WP 修改时间；结果区出现"上次同步"
# 5) 刷新页面 → 仍在登录态 → 切提纲标签 → 草稿回填（textarea=rawText、missing=[]）
# 6) 存档标签列表不含 outlines 内容；页面 HTML 含 robots noindex
# 清理: 测试草稿文件
```

## Review Focus（阶段 6 重点核对）

1. **system 前缀字节稳定性**（Task 4）：同一天无文件改动时 `OPTI_PROMPT + 背景块` 逐字节恒定（缓存不裂）；无提纲时与现状逐字节一致。
2. **WP 骨架保真**（Task 1/3）：渲染输出与 `2026-12-18-wp-page-skeleton.txt` 逐段对齐（iframe/信息行/编号/AI 问题/Links/结尾空段），动态值全转义。
3. **合并语义**（Task 2/3）：重提取只动 4 字段；sync 短路顺序与 spec 一致；成功后写盘失败不报 500。
4. **既有功能零回归**（Task 3/5）：存档列表/详情/下载/清空行为不变；`outlines/` 不出现在列表；`listen`/翻译管线无提纲时行为不变。
