# 后台页面（/houtai）实施计划

> 2026-12-14 变更：认证已由固定密码改为 TOTP 动态码（登录页伪装为账号+密码，后端只校验密码字段、账号非空判错）；以 [docs/2026-12-13_后台页面.md](../../2026-12-13_后台页面.md) 为准，本文认证细节为历史设计。

对应 spec：`docs/superpowers/specs/2026-12-13-admin-page-design.md`（已通过审核）

## Global Constraints

- 项目：`/home/zhenyi/ownprojects/livetrans`，前端根 `frontend/`，Nuxt 3 + Nitro（h3 1.12），无 lint/pre-commit；预检 = `yarn build` + 实测。
- 路由对普通观众无感知：页面 `/houtai`、接口 `/backend/api/houtai/*`；不得在任何主站页面/导航中加入口或链接；页面 noindex。
- 不引入新依赖；不修改现有 `/backend/api/clear`、`listen.ts`、`segments.ts` 的既有行为（只调用 `clearAllSegments()`）。
- 所有 admin API 响应 `Cache-Control: no-store`；预期错误返回 `{ok:false,error}` + 状态码，不抛 H3 默认错误页。
- 所有文件读写只落在 `<transcriptDir>/<YYYY>/<MM>/<date>.json`；日期必须过正则 + 日历校验。
- 密码为空时任何 admin 数据接口都 503，绝不接受 Cookie（防空 HMAC key 伪造）。
- 提交与部署在冒烟通过后执行；任务实现期间不提交。

## Interfaces

### `frontend/server/utils/adminAuth.ts`

```ts
export const ADMIN_COOKIE_NAME = 'admin_session'
export const ADMIN_SESSION_TTL_MS = 7 * 24 * 3600 * 1000

export function getAdminPassword(): string        // String(useRuntimeConfig().adminPassword || '')
export function isAdminConfigured(): boolean      // getAdminPassword().length > 0
export function signSessionToken(expMs: number): string
export function verifySessionToken(token: string | undefined, now?: number): boolean
export function isAdminLoggedIn(event: H3Event): boolean
export function adminGuard(event: H3Event): Record<string, any> | null
// 已配置且已登录 → null；未配置 → 503 + {ok:false,error:'admin_password_not_configured'}；
// 未登录 → 401 + {ok:false,error:'unauthorized'}；两种情况都设置 no-store。
export function loginRateState(event: H3Event): { blocked: boolean; retryAfterSec: number }
export function noteLoginFailure(event: H3Event): void
export function noteLoginSuccess(event: H3Event): void
```

- Session token：`v1.<expMs>.<hmacSha256Hex('v1.<expMs>')>`，key = 密码。
- 密码比较与签名比较都先 `sha256` 再 `timingSafeEqual`（定长，避免长度泄露/抛错）。
- 限速状态挂 `globalThis.__livetransAdminLogin`（dev HMR 防分裂）；窗口 10 分钟、最多 5 次失败。
- 限速键：`X-Forwarded-For` **首个**条目（CDN 写入的真实访客 IP），缺失时回落 socket IP。
  说明：`report.ts` 用链尾是因为它的目标是防刷屏、共享键可接受；登录限速若用链尾（Caddy 回源/家里出口 IP）会让全站共用一个桶，攻击者 5 次错误即可锁死管理员登录，故用链首。
- `isHttpsRequest(event)`：`x-forwarded-proto` 首个值或 `getRequestURL(event).protocol` 为 https。
- `setCookie` 的 `maxAge` 单位是**秒**，实现写 `ADMIN_SESSION_TTL_MS / 1000`（604800），不得直接传毫秒。
- 登录失败路径 `console.log('[admin] login failed key=' + key)`（仅 IP，便于生产复验确认 XFF 形态）。

### `frontend/server/utils/transcripts.ts`

```ts
export function transcriptRoot(): string
// resolve(process.cwd(), String(useRuntimeConfig().transcriptDir || 'transcripts'))
export function isRealCalendarDate(date: string): boolean
// ^\d{4}-\d{2}-\d{2}$ + Date.UTC 回写年/月/日一致（拒绝 2026-13-99、2026-02-30）
export function transcriptFilePath(date: string): string
// <root>/<yyyy>/<mm>/<date>.json；调用前必须先通过 isRealCalendarDate
```

### API 契约（与 spec 一致）

- `POST /backend/api/houtai/login`：`{password}` → `{ok:true}` + Set-Cookie；400/401/429/503。
- `POST /backend/api/houtai/logout` → `{ok:true}` + 清 Cookie。
- `GET /backend/api/houtai/session` → `{ok:true,loggedIn,configured}`。
- `POST /backend/api/houtai/clear` → `{ok:true}`；401/503。
- `GET /backend/api/houtai/transcripts` → `{ok:true,items:[{date,size,modifiedAt}]}`（size=字节 number，modifiedAt=epoch ms number），日期倒序；401/503。
- `GET /backend/api/houtai/transcript?date=YYYY-MM-DD[&download=1]` → 存档原文；400/401/404/500/503。
- 方法约束：`login` 要求 JSON body；`clear`/`logout` 只要求方法为 POST（其他方法由框架返回 404/405（非 500）），**不要求请求体**。
- XFF 取链首，不要照抄 `report.ts` 的链尾实现（该文件注释是"对端 IP 追加在链尾"，与登录限速需要的访客 IP 口径不同）。

## Task 1：认证工具与登录/登出/会话接口

**Files**
- 新建 `frontend/server/utils/adminAuth.ts`
- 新建 `frontend/server/routes/backend/api/houtai/login.post.ts`
- 新建 `frontend/server/routes/backend/api/houtai/logout.post.ts`
- 新建 `frontend/server/routes/backend/api/houtai/session.get.ts`
- 修改 `frontend/nuxt.config.ts`：runtimeConfig 增加 `adminPassword: process.env.ADMIN_PASSWORD || ""`

**Steps**
1. 实现 `adminAuth.ts`（签名/校验/Guard/限速/https 判定，全部用 `node:crypto` 与 h3 自动导入）；限速 Map 超过 1000 条时顺带清理已过期条目。
2. `login.post.ts`：未配置 → 503；限速 → 429 + `Retry-After`；`readBody` 失败或非字符串/空密码 → 400；比对失败 → `noteLoginFailure` + 401（日志键做 `replace(/[\r\n\t]/g,' ')` 清理）；成功 → `noteLoginSuccess` + `setCookie(..., { maxAge: ADMIN_SESSION_TTL_MS / 1000, secure: isHttpsRequest(event), httpOnly: true, sameSite: 'strict', path: '/' })`。
3. `logout.post.ts`：仅接受 POST（其他方法由框架返回 404/405，不要求 body）；`deleteCookie(event, ADMIN_COOKIE_NAME, { path: '/' })`，返回 `{ok:true}`。
4. `session.get.ts`：返回 `{ok:true, loggedIn, configured}`，设置 no-store。
5. nuxt.config 增加 `adminPassword`。

**Verification**
```bash
# dev 服务放后台/tmux；GET 路由的头检查一律用 curl -s -D - -o /dev/null（HEAD 在 h3 下可能 404/405，不可依赖）
cd /home/zhenyi/ownprojects/livetrans/frontend
MONITOR_ENABLED=0 NUXT_ADMIN_PASSWORD='test-admin-pass' NITRO_PORT=3999 PORT=3999 yarn dev --port 3999 > /tmp/lt-admin-dev.log 2>&1 &
# 等待端口就绪（有界轮询，不用固定 sleep）
for i in $(seq 1 40); do curl -s -o /dev/null localhost:3999 && break; sleep 1; done
# 错误密码
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:3999/backend/api/houtai/login \
  -H 'Content-Type: application/json' -H 'X-Forwarded-For: 10.9.9.1' -d '{"password":"wrong"}'   # 401
# 正确密码 + 存 Cookie
curl -s -c /tmp/lt-admin-cookie -X POST localhost:3999/backend/api/houtai/login \
  -H 'Content-Type: application/json' -H 'X-Forwarded-For: 10.9.9.1' -d '{"password":"test-admin-pass"}'  # {"ok":true}
# 会话探活 + Cookie 属性 + no-store
curl -s -b /tmp/lt-admin-cookie localhost:3999/backend/api/houtai/session   # {"ok":true,"loggedIn":true,"configured":true}
curl -s -D - -o /dev/null -b /tmp/lt-admin-cookie localhost:3999/backend/api/houtai/session | grep -i 'cache-control'   # no-store
curl -s -D - -o /dev/null -X POST localhost:3999/backend/api/houtai/login \
  -H 'Content-Type: application/json' -d '{"password":"test-admin-pass"}' | grep -i 'set-cookie'   # HttpOnly; SameSite=Strict
# 限速（独立 IP 键）：连续 6 次错误，第 6 次 429
for i in $(seq 1 6); do curl -s -o /dev/null -w '%{http_code} ' -X POST localhost:3999/backend/api/houtai/login \
  -H 'Content-Type: application/json' -H 'X-Forwarded-For: 10.9.9.2' -d '{"password":"bad"}'; done; echo   # 401 401 401 401 401 429
# 非法请求体/错误方法
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:3999/backend/api/houtai/login -H 'Content-Type: application/json' -d '{bad json'   # 400
curl -s -o /dev/null -w '%{http_code}\n' localhost:3999/backend/api/houtai/login                                                            # 404/405/400（框架行为），不得 500
```
预期：状态码与上面注释一致；Cookie 含 `HttpOnly`、`SameSite=Strict`。
**空密码场景**：依赖 Task 2 的 `transcripts` 路由，放到 Task 2 验证末尾执行（见下），Task 1 不单独跑。

## Task 2：存档列表/详情/下载与清空接口

**Files**
- 新建 `frontend/server/utils/transcripts.ts`（`transcriptRoot` / `isRealCalendarDate` / `transcriptFilePath`）
- 新建 `frontend/server/routes/backend/api/houtai/transcripts.get.ts`
- 新建 `frontend/server/routes/backend/api/houtai/transcript.get.ts`
- 新建 `frontend/server/routes/backend/api/houtai/clear.post.ts`

**Steps**
1. 实现 `server/utils/transcripts.ts`（签名见 Interfaces）。
2. 列表：`readdir` 年份（`^\d{4}$`）→ 月份（`^\d{2}$`）→ 文件（`^(\d{4})-(\d{2})-(\d{2})\.json$`，且年月与目录一致）；`stat` 取 size/mtimeMs；按 date 倒序；根目录 ENOENT → 空列表；其他读取错误 → 500；整体 try/catch。
3. 详情：`date` 必须通过 `isRealCalendarDate`，否则 400；`readFile` 后 `JSON.parse` 校验（损坏/非法 JSON → 500 `{ok:false,error:'internal_error'}`）；ENOENT → 404；整个 handler try/catch。成功设置 `Content-Type: application/json; charset=utf-8`，`download=1` 时加 `Content-Disposition: attachment; filename="livetrans-<date>.json"`；返回存档原文（解析校验用，响应仍返回原字符串）。
4. 清空：仅接受 POST（其他方法由框架返回 404/405，不要求 body）；`adminGuard` → `clearAllSegments()` → `{ok:true}`。
5. 所有接口 `adminGuard(event)` 先行；guard 返回非 null 直接 return；每个响应带 `Cache-Control: no-store`。

**Verification**
```bash
cd /home/zhenyi/ownprojects/livetrans
# 本任务独立起 dev（先清掉上一个任务的 3999 服务）；LLM 指向不可达避免真实调用
pkill -f '[n]uxt dev' || true
sleep 2
cd frontend
MONITOR_ENABLED=0 NUXT_ADMIN_PASSWORD='test-admin-pass' OPENAI_BASE_URL='http://127.0.0.1:9' \
  NITRO_PORT=3999 PORT=3999 yarn dev --port 3999 > /tmp/lt-admin-dev.log 2>&1 &
for i in $(seq 1 40); do curl -s -o /dev/null localhost:3999 && break; sleep 1; done
curl -s -c /tmp/lt-admin-cookie -X POST localhost:3999/backend/api/houtai/login \
  -H 'Content-Type: application/json' -H 'X-Forwarded-For: 10.9.9.1' -d '{"password":"test-admin-pass"}' >/dev/null
cd /home/zhenyi/ownprojects/livetrans
# fixture（真实存档优先；不覆盖已有文件；stub 补齐详情页要展示的四项元信息）
mkdir -p frontend/transcripts/2026/12
[ -s frontend/transcripts/2026/12/2026-12-13.json ] || \
  scp mini:/opt/livetrans/transcripts/2026/12/2026-12-13.json frontend/transcripts/2026/12/
[ -s frontend/transcripts/2026/12/2026-12-13.json ] || \
  printf '%s' '{"date":"2026-12-13","savedAt":"2026-12-13 09:27:10","saveReason":"stream_stopped","streamState":"no_stream","segmentCount":1,"fullTextZh":"测试","fullTextEn":"test","segments":[],"current":null}' \
    > frontend/transcripts/2026/12/2026-12-13.json
# 未登录（列表/详情/清空三处都 401）
curl -s -o /dev/null -w '%{http_code} ' localhost:3999/backend/api/houtai/transcripts   # 401
curl -s -o /dev/null -w '%{http_code} ' 'localhost:3999/backend/api/houtai/transcript?date=2026-12-13'  # 401
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:3999/backend/api/houtai/clear    # 401
# 列表（带 Cookie）
curl -s -b /tmp/lt-admin-cookie localhost:3999/backend/api/houtai/transcripts   # items[0].date == "2026-12-13"
curl -s -D - -o /dev/null -b /tmp/lt-admin-cookie localhost:3999/backend/api/houtai/transcripts | grep -i 'cache-control'  # no-store
# 详情/下载（GET 头检查用 -D -，HEAD 不可依赖，用 -D -）
curl -s -b /tmp/lt-admin-cookie 'localhost:3999/backend/api/houtai/transcript?date=2026-12-13' | head -c 80
curl -s -D - -o /dev/null -b /tmp/lt-admin-cookie 'localhost:3999/backend/api/houtai/transcript?date=2026-12-13&download=1' | grep -i 'content-disposition'  # attachment; filename="livetrans-2026-12-13.json"
curl -s -D - -o /dev/null -b /tmp/lt-admin-cookie 'localhost:3999/backend/api/houtai/transcript?date=2026-12-13' | grep -i 'cache-control'  # no-store
# 非法日期/不存在
curl -s -o /dev/null -w '%{http_code} ' -b /tmp/lt-admin-cookie 'localhost:3999/backend/api/houtai/transcript?date=../etc/passwd'   # 400
curl -s -o /dev/null -w '%{http_code} ' -b /tmp/lt-admin-cookie 'localhost:3999/backend/api/houtai/transcript?date=2026-13-99'     # 400
curl -s -o /dev/null -w '%{http_code}\n' -b /tmp/lt-admin-cookie 'localhost:3999/backend/api/houtai/transcript?date=2000-01-01'     # 404
# 损坏文件 → 500 且为 JSON 错误体（按日期推导的路径是 2026/01）
mkdir -p frontend/transcripts/2026/01
printf 'not-json' > frontend/transcripts/2026/01/2026-01-02.json
curl -s -o /dev/null -w '%{http_code}\n' -b /tmp/lt-admin-cookie 'localhost:3999/backend/api/houtai/transcript?date=2026-01-02'   # 500
rm -f frontend/transcripts/2026/01/2026-01-02.json
# 错误方法/非法 body → 非 500 的统一错误
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:3999/backend/api/houtai/transcripts -H 'Content-Type: application/json' -d '{bad'  # 404/405 或 400
# 清空：先灌一条 confirmed（LLM 指向不可达，走回退），清空后用 WS init 验证
curl -s -X POST localhost:3999/backend/api/listen -H 'Content-Type: application/json' -d '{"confirmed":[{"start":"1.0","end":"2.0","text":"清空测试","opti_text":"","en_text":""}]}' >/dev/null
curl -s -b /tmp/lt-admin-cookie -X POST localhost:3999/backend/api/houtai/clear   # {"ok":true}
# 用 Playwright 页面执行：new WebSocket('ws://localhost:3999/backend/api/ws') 收到 init.confirmed 为空
```
**空密码场景**（本任务路由已齐备；独立脚本执行，结束杀进程并恢复 `.env`）：
```bash
pkill -f '[n]uxt dev' || true
sleep 2
cd /home/zhenyi/ownprojects/livetrans/frontend
mv .env /tmp/lt-env-backup
MONITOR_ENABLED=0 NITRO_PORT=3999 PORT=3999 setsid yarn dev --port 3999 > /tmp/lt-admin-dev2.log 2>&1 &
for i in $(seq 1 40); do curl -s -o /dev/null localhost:3999 && break; sleep 1; done
curl -s -o /dev/null -w '%{http_code} ' -X POST localhost:3999/backend/api/houtai/login -H 'Content-Type: application/json' -d '{"password":"x"}'  # 503
curl -s -o /dev/null -w '%{http_code} ' -H 'Cookie: admin_session=v1.9999999999999.deadbeef' localhost:3999/backend/api/houtai/transcripts  # 503
curl -s -o /dev/null -w '%{http_code}\n' -H 'Cookie: admin_session=v1.9999999999999.deadbeef' 'localhost:3999/backend/api/houtai/transcript?date=2026-12-13'  # 503
pkill -f '[n]uxt dev' || true
mv /tmp/lt-env-backup .env
ls -l .env   # 确认已恢复
```
失败时也必须执行恢复（脚本用 `trap` 或手动兜底），不得把 `.env` 留在 `/tmp`。

## Task 3：后台页面 UI

**Files**
- 新建 `frontend/pages/houtai.vue`

**Steps**
1. `useHead`：标题"livetrans 后台"、`meta robots noindex`。
2. 状态：`checking/configured/loggedIn/password/loginError/busy/items/selected/detail/detailLoading/tab/showSegments/confirmClear/clearing/notice`。
3. `onMounted` 请求 `/backend/api/houtai/session`（客户端，带 Cookie）；`configured=false` 显示未配置提示；`loggedIn=true` 加载列表；**session 请求本身失败（网络/500）显示"无法连接后台服务"与重试按钮，不停留在未定义加载态**。
4. 登录表单：回车提交；错误映射（401 密码错误、429 尝试过多、503 未配置、网络错误）。
5. 面板：登出、存档列表（日期/大小/本地时间）、点击选中加载详情。
6. 详情：顶部展示 `savedAt`/`saveReason`/`streamState`/`segmentCount` 四项元信息；中文/英文两个标签页（`fullTextZh`/`fullTextEn`）、逐句折叠（`opti_text || text` + `en_text`）、`current` 展示、下载链接。
7. 清空区：按钮 → 二次确认（确认清空/取消）→ POST clear → 成功/失败提示。
8. 任何 admin 请求返回 401 → 切回登录态并清空数据。
9. scoped CSS：浅色卡片风格、移动端单列、长文本 `white-space: pre-wrap`、按钮可见的 hover/focus 态。
10. 空列表显示"暂无存档"；`configured=false` 显示"后台未配置密码"；`checking` 期间显示加载态。
11. 不在主站任何页面/导航/组件中引用 `/houtai`（对普通观众完全无感知）。

**Verification**
- 先停 dev（共用 `.nuxt`）：`pkill -f '[n]uxt dev' || true`，再 `cd /home/zhenyi/ownprojects/livetrans/frontend && yarn build` 通过。
- Playwright（MCP）冒烟：先 `pkill -f '[n]uxt dev' || true; sleep 2`，然后显式起 dev（必须带 `MONITOR_ENABLED=0`，今天周日否则会触发真实值守）：
  ```bash
  cd /home/zhenyi/ownprojects/livetrans/frontend
  MONITOR_ENABLED=0 NUXT_ADMIN_PASSWORD='test-admin-pass' OPENAI_BASE_URL='http://127.0.0.1:9' \
    NITRO_PORT=3999 PORT=3999 yarn dev --port 3999 > /tmp/lt-admin-dev.log 2>&1 &
  for i in $(seq 1 40); do curl -s -o /dev/null localhost:3999 && break; sleep 1; done
  ```
  → 打开 `http://localhost:3999/houtai` → 输入测试密码 → 看到 2026-12-13 列表项 → 打开详情（四项元信息、中文全文、切英文、展开逐句、点下载触发请求）→ **刷新页面，仍停留在已登录面板，不出现登录框** → 登出 → 登录框回归 → 重新登录 → 清空按钮出现二次确认（点取消不执行；确认后成功提示）；**dev 运行期间**执行 `curl -s localhost:3999/houtai | grep -o 'name="robots" content="noindex"'` 验证 noindex。
- 空列表：临时把 fixture 目录改名，刷新页面显示"暂无存档"，恢复目录。
- 未配置态（可执行步骤）：停 dev → 移走 `frontend/.env` → `MONITOR_ENABLED=0 NITRO_PORT=3999 PORT=3999 yarn dev --port 3999` → 打开 `/houtai` 断言显示"后台未配置密码"且无登录表单 → 停 dev、恢复 `.env`（无论成败都必须恢复，成功后再 `ls -l .env` 确认）。
- 页面 HTML 含 `<meta name="robots" content="noindex">`。

## Task 4：配置接线、部署与文档

**Files**
- 修改 `frontend/docker-compose.yml`：environment 增加 `- NUXT_ADMIN_PASSWORD=${NUXT_ADMIN_PASSWORD}`
- 修改仓库根 `.gitignore`（`/home/zhenyi/ownprojects/livetrans/.gitignore`）：增加 `.superpowers/`
- 新建 `docs/2026-12-13_后台页面.md`（功能、接口、认证与安全、部署、验证、已知风险）
- 修改 `CLAUDE.md`：监控章节附近补后台页面说明 + docs 索引条目

**Steps**
1. 停掉验证用 dev：`pkill -f '[n]uxt dev' || true`。
2. compose 传密码（值不写死，走 `.env` 插值）。
3. 仓库根 `.gitignore` 忽略 `.superpowers/`（SDD 审核包在仓库根，放 `frontend/.gitignore` 无效）。
4. 文档与索引（含"生产不执行清空复验"这一对 spec 验证矩阵的有意偏离及原因）。
5. 部署前确认本地 `/home/zhenyi/ownprojects/livetrans/frontend/.env` 里 `NUXT_ADMIN_PASSWORD` 非空（sync-mini 会用本地 `.env` 覆盖 mini）：`awk -F= '/^NUXT_ADMIN_PASSWORD=/{print "len=" length($2)}' /home/zhenyi/ownprojects/livetrans/frontend/.env` 输出非 0。
6. 冒烟通过后执行部署（用户本次已明确授权冒烟后直接 push/sync/tellme）：`cd /home/zhenyi/ownprojects/livetrans/frontend && bash sync-mini.sh -b`（脚本内 `yarn build` 依赖 cwd 为 frontend，且无 `set -e`，不可从仓库根调用），然后做生产复验（非破坏性）。
7. 生产复验命令：
```bash
curl -s -o /dev/null -w '%{http_code}\n' https://realtime.hainingchurch.cn/houtai          # 200
# 密码走 stdin，不出现在进程参数；从 mini 读取但不回显
PASS=$(ssh mini "grep '^NUXT_ADMIN_PASSWORD=' /opt/livetrans/.env | cut -d= -f2-")
[ -n "$PASS" ] || { echo 'mini 上的 NUXT_ADMIN_PASSWORD 为空，停止复验'; exit 1; }
printf '{"password":"%s"}' "$PASS" | curl -s -D /tmp/lt-prod-login-headers -c /tmp/lt-prod-cookie -X POST \
  https://realtime.hainingchurch.cn/backend/api/houtai/login \
  -H 'Content-Type: application/json' --data-binary @-                                   # {"ok":true}
grep -i 'set-cookie' /tmp/lt-prod-login-headers   # HttpOnly; SameSite=Strict; Secure（https 下；若缺 Secure 先核对 CDN→home→mini 的 X-Forwarded-Proto 透传，不要直接判定实现错误）
# 列表结构断言（不硬编码日期；无条目时提示但不误判为失败）
curl -s -b /tmp/lt-prod-cookie https://realtime.hainingchurch.cn/backend/api/houtai/transcripts \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["ok"] and isinstance(d["items"],list); print("items=",len(d["items"]), "first=", d["items"][0] if d["items"] else None)'
DATE=$(curl -s -b /tmp/lt-prod-cookie https://realtime.hainingchurch.cn/backend/api/houtai/transcripts \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["items"][0]["date"] if d["items"] else "")')
if [ -n "$DATE" ]; then
  curl -s -D - -o /dev/null -b /tmp/lt-prod-cookie "https://realtime.hainingchurch.cn/backend/api/houtai/transcript?date=$DATE&download=1" | grep -i 'content-disposition'
fi
curl -s -D - -o /dev/null -b /tmp/lt-prod-cookie https://realtime.hainingchurch.cn/backend/api/houtai/transcripts | grep -i 'cache-control'   # no-store
# XFF 形态核对：带自定义 XFF 的失败登录，看容器日志里记录的 key 是真实出口还是被 CDN 覆盖
curl -s -o /dev/null -X POST https://realtime.hainingchurch.cn/backend/api/houtai/login \
  -H 'Content-Type: application/json' -H 'X-Forwarded-For: 203.0.113.9' -d '{"password":"definitely-wrong"}'
ssh mini "docker logs livetrans 2>&1 | grep '\[admin\] login failed' | tail -1"   # 观察 key 是否为 203.0.113.9
```
生产不做清空操作（有意偏离 spec 验证矩阵：容器重建后内存本来就是空的，清空没有实际验证价值；已在文档记录）。

## Review Focus（每项须在实现中可验证）

1. **空密码伪造**：Task 2「空密码场景」——登录 503、带伪造 Cookie 访问列表/详情仍 503。
2. **路径穿越**：Task 2 验证——`date=../etc/passwd`/`2026-13-99` → 400、`2000-01-01` → 404。
3. **登录限速键**：Task 1 限速用例用不同 XFF 头隔离；Task 4 生产用 `203.0.113.9` 失败登录核对日志 key，确认 CDN 覆盖/追加行为。
4. **CDN 缓存**：Task 1/2 本地 `grep cache-control` = no-store；Task 4 生产响应头同样核对。
5. **SSR/水合**：Task 3 Playwright 冒烟包含"刷新后仍在已登录面板"。
6. **会话安全**：Task 1 检查 Set-Cookie 的 `HttpOnly/SameSite=Strict`；Task 3 登出后回归登录框。
7. **清空确认**：Task 3 冒烟先点取消（不执行）再确认（成功提示）；Task 2 用 WS init 验证内存已清空。
8. **错误兼容**：Task 1 非法 JSON body；Task 2 损坏文件 → 500 统一 JSON、错误方法非 500；Task 3 空列表/未配置态。