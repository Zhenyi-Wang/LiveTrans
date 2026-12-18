# 后台页面（/houtai）设计

> 2026-12-14 变更：认证已由固定密码改为 TOTP 动态码（登录页伪装为账号+密码，后端只校验密码字段、账号非空判错）；以 [docs/2026-12-13_后台页面.md](../../2026-12-13_后台页面.md) 为准，本文认证细节为历史设计。

日期：2026-12-13
状态：待审核

## 背景与目标

livetrans 前端（mini 上的 Nuxt 3 + Nitro）需要一个公网可访问的后台页面，只给管理员本人使用。本轮范围两项：

1. 把现有"清空字幕"能力做成页面按钮（执行 `clearAllSegments()`，与周三 00:00 的 cron 清空同义）。
2. 查看主日字幕存档历史：列出 `transcripts/<YYYY>/<MM>/<YYYY-MM-DD>.json`，在线看中英文全文与逐句明细，下载原始 JSON。
3. 页面对普通用户完全无感知：主站任何位置不加入口/链接，页面路由使用 `/houtai`（不用通用名 `/admin`），管理接口命名空间为 `/backend/api/houtai/*`，页面 robots noindex。隐蔽性不是安全边界，鉴权仍以密码 + 签名 Cookie 为准。

## 非目标

- 不做多用户、角色权限、注册、找回密码。
- 不做历史文件删除、重命名、上传。
- 不做系统状态面板、转录控制、手动触发存档（后续版本再加）。
- 不修改现有 `/backend/api/clear` 的公开行为，也不改周三 cron。
- 不引入 UI 组件库或新依赖。

## 使用场景

管理员在手机或电脑上打开 `https://realtime.hainingchurch.cn/houtai`，密码登录后：

- 翻看某天主日的中英文全文，或下载 JSON 存档；
- 在测试结束/开播前等需要的时候，清空当前内存里的字幕。

## 约束

- 运行环境：mini Docker 容器，工作目录 `/app`，存档目录默认 `transcripts`（宿主 `/opt/livetrans/transcripts` 绑定挂载）。
- 密码来源：`.env` 的 `NUXT_ADMIN_PASSWORD`（当前 8 位，偏弱；本轮限速兜底，建议管理员之后更换更强密码）。compose 目前未把该变量传入容器，需要补。
- 公网暴露：所有数据接口必须服务端鉴权；登录需防撞库；文件读取需防路径穿越；状态变更接口需防 CSRF。
- 现有代码风格：Nitro 文件路由、`defineEventHandler`、无 lint 工具链；预检以 `yarn build` + 实测为准。

## 设计决策

### 认证

- 登录接口：`POST /backend/api/houtai/login`，JSON `{password}`，用 `crypto.timingSafeEqual` 与运行时配置的密码比对（等长填充后比较，避免长度泄露）。
- 会话 Cookie：`admin_session`，值由 `v1.<expMs>.<hex>` 拼成，其中 `hex = hmacSha256(adminPassword, 'v1.<expMs>')` 的十六进制；HMAC key = `adminPassword`（不引入额外密钥；改密码即全部会话失效，属预期）；有效期 7 天。
- Cookie 属性：`httpOnly`、`sameSite: 'strict'`、`path: '/'`、`maxAge: 604800`；`secure` 依据 `x-forwarded-proto` 或请求协议为 https 时开启（兼容局域网 http 访问）。
- 校验：每个后台数据接口调用 `requireAdmin(event)`；签名不符或过期 → 401 `{ok:false,error:'unauthorized'}`；**密码未配置时一律 503 `{ok:false,error:'admin_password_not_configured'}`，绝不接受任何 Cookie（空 key 不允许签发/校验）**。集中实现于 `server/utils/adminAuth.ts`。
- 登出：`POST /backend/api/houtai/logout` 删除 Cookie。
- 会话探活：`GET /backend/api/houtai/session` 返回 `{ok:true,loggedIn:boolean,configured:boolean}`，供页面决定显示登录框、面板还是"未配置密码"提示。该接口不要求登录。
- 登录限速：内存 Map 按 IP 计失败次数；10 分钟窗口内最多 5 次失败，超出返回 429 `{ok:false,error:'too_many_attempts'}`；登录成功清空该 IP 计数；Map 超过 1000 条时顺带清理过期项。限速键取 `X-Forwarded-For` **首个**条目（CDN 写入的访客 IP），缺失时回落 socket IP——链尾是 Caddy/家里出口的共享 IP，全站共用一个限速桶会让攻击者 5 次错误即锁死管理员登录。登录失败日志记录实际使用的限速键（仅 IP），生产复验时据此确认 CDN 是覆盖还是追加客户端自带 XFF。
- 未配置密码：登录返回 503 `{ok:false,error:'admin_password_not_configured'}`；页面依据 session.configured=false 直接提示"后台未配置密码"。

### 清空字幕

- `POST /backend/api/houtai/clear`（需登录）→ 调用 `clearAllSegments()`，返回 `{ok:true}`。
- 页面按钮点击后进入二次确认态（"确认清空"/"取消"），确认才发请求；成功后提示"已清空"。失败提示错误，不误导为成功。
- 该接口与现有公开 `/backend/api/clear` 相互独立。

### 历史存档

- 列表：`GET /backend/api/houtai/transcripts`（需登录）扫描 `<transcriptDir>/<YYYY>/<MM>/<YYYY-MM-DD>.json`，只接受严格命名；返回 `{ok:true,items:[{date,size,modifiedAt}]}`，按日期倒序。目录不存在返回空列表。
- 详情：`GET /backend/api/houtai/transcript?date=YYYY-MM-DD`（需登录）。日期先做**真实日历校验**（解析后回写年/月/日必须一致，`2026-13-99`、`2026-02-30` 均非法）→ 非法 400；合法但文件不存在 → 404；成功返回存档 JSON 原文（`application/json`）。
- 下载：同接口加 `download=1`，返回同样内容并附 `Content-Disposition: attachment; filename="livetrans-<date>.json"`。
- 路径安全：日期通过正则 + 日历校验后，由日期重组成 `<root>/<yyyy>/<mm>/<date>.json`，不接受任意路径；`<root>` 为 `path.resolve(process.cwd(), transcriptDir)`。
- 页面展示：
  - 列表：日期、文件大小、修改时间，点击行选中；
  - 详情：顶部显示 `savedAt`、`saveReason`、`streamState`、`segmentCount`；中文/英文两个标签页展示 `fullTextZh`/`fullTextEn`；可折叠的逐句列表（`segments` 的 start/end/text/opti_text/en_text，中文优先展示 `opti_text || text`）；存在末尾未确认句时展示 `current`；下载按钮；
  - 空列表显示"暂无存档"。

### 页面与配置

- 新增 `frontend/pages/houtai.vue`，`useHead` 设置标题与 `robots: noindex`。
- 页面加载在 `onMounted`（客户端）请求 session（避免 SSR 内部 $fetch 不带 Cookie 导致刷新后误判未登录）；未登录显示密码表单（回车提交、错误/限速提示），已登录显示面板（登出按钮），未配置密码显示提示。
- `nuxt.config.ts` 的 runtimeConfig 增加 `adminPassword: process.env.ADMIN_PASSWORD || ""`，运行时由 `NUXT_ADMIN_PASSWORD` 覆盖。
- `docker-compose.yml` 的 environment 增加 `- NUXT_ADMIN_PASSWORD=${NUXT_ADMIN_PASSWORD}`。
- 所有 admin API 响应设置 `Cache-Control: no-store`。
- 预期错误（参数/鉴权/限速/未配置/不存在）统一用 `setResponseStatus + 返回 {ok:false,error}` 的 JSON 体，不抛 H3 默认错误页；未预期异常 catch 后返回 500 `{ok:false,error:'internal_error'}`（不泄露堆栈/路径）。
- 部署仍走 `sync-mini.sh`；无需改 Caddy/CDN（`/houtai` 与 `/backend/api/houtai/*` 走现有反代）。

## 接口契约

| 方法 | 路径 | 鉴权 | 请求 | 成功响应 | 失败 |
|---|---|---|---|---|---|
| POST | `/backend/api/houtai/login` | 无 | `{password:string}` | `{ok:true}` + Set-Cookie | 400 参数缺失；401 密码错误；429 限速；503 未配置 |
| POST | `/backend/api/houtai/logout` | 无 | - | `{ok:true}` + 清 Cookie | - |
| GET | `/backend/api/houtai/session` | 无 | - | `{ok:true,loggedIn:boolean,configured:boolean}` | - |
| POST | `/backend/api/houtai/clear` | Cookie | - | `{ok:true}` | 401；503 未配置 |
| GET | `/backend/api/houtai/transcripts` | Cookie | - | `{ok:true,items:[...]}` | 401；503 未配置 |
| GET | `/backend/api/houtai/transcript?date=&download=` | Cookie | date | JSON 原文 / 附件 | 400 非法日期；401；404 不存在；500 读取失败；503 未配置 |

## 错误与边界

- 所有 admin API 统一 JSON 错误体 `{ok:false,error:string}`，不返回堆栈与绝对路径。
- 日期先过正则再过年月日合法性校验：`2026-13-99`、`2026-02-30` → 400；格式合法但文件不存在 → 404。
- 存档文件损坏/非法 JSON：详情接口返回 500，列表不受影响。
- 会话过期/密码修改：接口 401，页面收到 401 后回到登录态。
- 未配置密码：登录/数据接口均 503，任何 Cookie 都不被接受（防止空 key 伪造签名）。
- CSRF：Cookie `SameSite=Strict` + 状态变更接口只接受 JSON 请求体/方法；不额外引入 token。
- 恒定时间比较失败时也走同一错误文案，不区分"用户不存在"与"密码错误"。
- 所有 admin API 响应带 `Cache-Control: no-store`，避免 CDN/浏览器缓存鉴权结果与存档内容。

## 验证

1. 构建：`yarn build` 通过。
2. 本地 dev（`MONITOR_ENABLED=0`，`NUXT_ADMIN_PASSWORD=test-...`）：
   - 无 Cookie 访问列表/详情/清空 → 401；
   - 错误密码 → 401；连续 6 次 → 429（换 IP 头可复位）；
   - 正确密码 → Set-Cookie；带 Cookie 列表返回 fixture 日期；
   - 详情返回完整 JSON；`download=1` 带 attachment 头；
   - `date=../etc/passwd` → 400；`date=2026-13-99` → 400（日历非法）；合法但不存在（如 `2000-01-01`）→ 404；
   - 未配置密码场景（不传 `NUXT_ADMIN_PASSWORD` 启动）→ 登录 503，带任意伪造 Cookie 访问列表仍 503；
   - 先 POST listen 灌字幕再调清空，`/backend/api/ws` 的 init 数据（或再次 listen 的副作用）可验证内存已清空。
3. 浏览器冒烟（Playwright）：打开 `/houtai` → 登录 → 打开某历史日期 → 中英文切换 → 下载 → 清空确认。
4. 部署后生产复验：curl 登录（密码不回显）、带 Cookie 列表/详情/下载/清空；确认 `/houtai` 页面可打开。

## 已知风险

- 8 位密码偏弱：靠 10 分钟 5 次限速兜底，仍建议管理员更换更长密码（只改 `.env`，无需改代码）。
- 限速键取 XFF 链首：若 CDN 采用"追加客户端自带 XFF"而非覆盖，链首可被伪造、攻击者可轮换绕过 5 次限速；生产复验时用带自定义 XFF 的失败登录核对日志里的 key，若确认可伪造，后续可改为"链首 + 全局失败总量"双阈值（本轮先按链首实施并记录风险）。
- 会话 HMAC key 复用密码：改密码会使全部会话失效，属预期行为。
- 存档全文可能较大（单场约 450KB）：详情接口整包返回，页面一次性渲染；当前规模可接受。
- 现有 `/backend/api/clear` 公开无鉴权是既有问题，本轮不改；后台按钮使用独立鉴权接口。