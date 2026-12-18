<script setup lang="ts">
// 后台页面(/houtai): 账号+密码登录(后端只校验密码字段, 密码为 TOTP 动态码) + 主日字幕存档浏览/下载 + 清空当前字幕
// 登录表单按普通账号密码形态提交(账号可留空); 账号带非空值时后端一律判错
// 对普通观众完全无感知: 主站任何位置不加入口/链接, 页面 robots noindex
// 认证走 /backend/api/houtai/* 的签名 Cookie; 任何 admin 接口 401 → 回登录态

useHead({
  title: 'livetrans 后台',
  meta: [{ name: 'robots', content: 'noindex' }],
})

interface TranscriptItem {
  date: string
  size: number
  modifiedAt: number
}

interface TranscriptSegment {
  id?: string
  start?: string
  end?: string
  text?: string
  opti_text?: string
  en_text?: string
}

interface TranscriptDetail {
  date?: string
  savedAt?: string
  saveReason?: string
  streamState?: string
  segmentCount?: number
  fullTextZh?: string
  fullTextEn?: string
  segments?: TranscriptSegment[]
  current?: TranscriptSegment | null
}

// ===== 讲道提纲(与服务端 outline.ts 形状一致, 页面内独立声明) =====
interface OutlinePoint {
  level: number
  text: string
}

interface OutlineDoc {
  date: string
  rawText: string
  fields: { zh: OutlineFields; en: OutlineFields }
  questionEn: string
  extractedAt: string
  syncedAt: string | null
  wpModified: string | null
}

interface OutlineFields {
  scripture: string
  hymns: string[]
  choir: string[]
  speaker: string
  title: string
  points: OutlinePoint[]
}

// ===== 页面状态 =====
const checking = ref(true) // 首次 session 探测中
const sessionError = ref(false) // session 请求本身失败(网络/500)
const configured = ref(false) // 后台是否配置了密码
const loggedIn = ref(false)

const account = ref('')
const password = ref('')
const loginError = ref('')
const loginBusy = ref(false)
const loggingOut = ref(false)

const items = ref<TranscriptItem[]>([])
const listLoading = ref(false)
const listError = ref('')

const selected = ref('')
const detail = ref<TranscriptDetail | null>(null)
const detailLoading = ref(false)
const detailError = ref('')
const tab = ref<'zh' | 'en'>('zh')
const showSegments = ref(false)

const confirmClear = ref(false)
const clearing = ref(false)
const notice = ref<{ type: 'ok' | 'err'; text: string } | null>(null)

// ===== 页面级标签: 字幕存档 | 讲道提纲 =====
const mainTab = ref<'archive' | 'outline'>('archive')

// ===== 讲道提纲状态 =====
const outlineDate = ref('') // 当前编辑的日期(YYYY-MM-DD, 由 GET 响应或用户选择决定)
const outlineDoc = ref<OutlineDoc | null>(null) // 服务端草稿(含 extractedAt/syncedAt)
const outlineMissing = ref<string[]>([]) // 必填缺失, 全程只取服务端响应(UI 不自行判定)
const outlineRaw = ref('') // 输入框文本(加载草稿时回填 rawText)
const outlineLoading = ref(false)
const outlineError = ref('')
const extractBusy = ref(false)
const extractError = ref('')
const syncBusy = ref(false)
const confirmSync = ref(false)
const hymnalNoInput = ref('') // 诗歌 iframe 序号手动覆盖: 留空=自动选号, 仅本次同步生效(不落盘)
const outlineNotice = ref<{ type: 'ok' | 'err'; text: string } | null>(null)

// 详情/提纲请求序号: 快速切换不同日期时丢弃过期响应
let detailSeq = 0
let outlineSeq = 0

// ===== 文案映射 =====
const SAVE_REASON_LABELS: Record<string, string> = {
  stream_stopped: '直播停止后存档',
  deadline: '到达截止时间兜底存档',
}

const STREAM_STATE_LABELS: Record<string, string> = {
  ok: '直播中（音频正常）',
  silent: '直播中（无声）',
  no_stream: '无直播流',
  unknown: '未知',
  unreachable: '转录服务不可达',
}

function saveReasonLabel(value?: string): string {
  if (!value) return '-'
  return SAVE_REASON_LABELS[value] || value
}

function streamStateLabel(value?: string): string {
  if (!value) return '-'
  return STREAM_STATE_LABELS[value] || value
}

// ===== 讲道提纲文案与展示编号 =====
const MISSING_LABELS: Record<string, string> = {
  scripture: '经文',
  hymns: '赞美诗',
  choir: '诗班',
  speaker: '讲员',
  title: '题目',
  points: '讲道要点',
}

const missingLabelsText = computed(() => outlineMissing.value.map((k) => MISSING_LABELS[k] || k).join('、'))

function joinList(list: string[] | undefined, sep = '、'): string {
  return Array.isArray(list) ? list.join(sep) : ''
}

// 以下编号函数为页面展示专用(display-only): 与服务端 outlineRender.ts 逻辑形式一致但独立实现,
// 不 import 服务端模块, 保持页面自包含; 服务端渲染才是同步到 WP 的权威编号
function romanNumeral(n: number): string {
  const pairs: Array<[number, string]> = [
    [1000, 'M'], [900, 'CM'], [500, 'D'], [400, 'CD'], [100, 'C'], [90, 'XC'],
    [50, 'L'], [40, 'XL'], [10, 'X'], [9, 'IX'], [5, 'V'], [4, 'IV'], [1, 'I'],
  ]
  let out = ''
  let rest = Math.trunc(n)
  for (const [val, sym] of pairs) {
    while (rest >= val) {
      out += sym
      rest -= val
    }
  }
  return out
}

function letterIndex(n: number): string {
  let out = ''
  let rest = Math.max(0, Math.trunc(n))
  while (rest > 0) {
    rest -= 1
    out = String.fromCharCode(97 + (rest % 26)) + out
    rest = Math.floor(rest / 26)
  }
  return out
}

interface DisplayPoint {
  level: number
  text: string
  label: string
}

// 要点树逐层运行计数编号: L1→I./II. L2→1./2. L3→(1)(2) L4→a./b.; 计数器随上层序号变化复位
function displayPoints(points: OutlinePoint[] | undefined): DisplayPoint[] {
  const counters = [0, 0, 0, 0]
  const out: DisplayPoint[] = []
  for (const pt of points || []) {
    const level = Math.min(4, Math.max(1, Math.trunc(pt.level) || 1))
    counters[level - 1] += 1
    for (let i = level; i < 4; i++) counters[i] = 0
    let label: string
    if (level === 1) label = `${romanNumeral(counters[0])}.`
    else if (level === 2) label = `${counters[1]}.`
    else if (level === 3) label = `(${counters[2]})`
    else label = `${letterIndex(counters[3])}.`
    out.push({ level, text: String(pt.text ?? ''), label })
  }
  return out
}

// 诗歌 iframe 自动选号(展示用, 与服务端 pickHymnalNumber 逻辑一致): 众唱1→献唱1→献唱2→众唱2
// 取第一个纯数字; 混合条目(奇异恩典、398)按分隔符拆分取数字; 全无→1。手动覆盖仅作用于本次同步请求
function clientPickHymnalNo(f: { hymns?: string[]; choir?: string[] }): string {
  const slots = [f.hymns?.[0], f.choir?.[0], f.choir?.[1], f.hymns?.[1]]
  for (const s of slots) {
    if (typeof s !== 'string') continue
    const v = s.trim()
    if (!v) continue
    if (/^\d+$/.test(v)) return v
    for (const part of v.split(/[、,，/]/)) {
      const t = part.trim()
      if (/^\d+$/.test(t)) return t
    }
  }
  return '1'
}

const autoHymnalNo = computed(() =>
  outlineDoc.value ? clientPickHymnalNo(outlineDoc.value.fields.en) : '',
)

// 中英两栏展示块(题目/经文/诗歌/诗班/讲员 + 要点树), 值为空显示 —
const outlineLangBlocks = computed(() => {
  const doc = outlineDoc.value
  if (!doc) return []
  const f = doc.fields
  return [
    {
      key: 'zh',
      heading: '中文',
      rows: [
        ['题目', f.zh.title],
        ['经文', f.zh.scripture],
        ['诗歌', joinList(f.zh.hymns)],
        ['诗班', joinList(f.zh.choir)],
        ['讲员', f.zh.speaker],
      ] as Array<[string, string]>,
      points: displayPoints(f.zh.points),
    },
    {
      key: 'en',
      heading: 'English',
      rows: [
        ['Title', f.en.title],
        ['Scripture', f.en.scripture],
        ['Hymns', joinList(f.en.hymns, ', ')],
        ['Choir', joinList(f.en.choir, ', ')],
        ['Speaker', f.en.speaker],
      ] as Array<[string, string]>,
      points: displayPoints(f.en.points),
    },
  ]
})

// ===== 格式化 =====
const shanghaiFormatter = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hourCycle: 'h23',
})

function formatModified(epochMs: number): string {
  const n = Number(epochMs)
  if (!Number.isFinite(n) || n <= 0) return '-'
  const parts = shanghaiFormatter.formatToParts(new Date(n))
  const pick = (type: string) => parts.find((p) => p.type === type)?.value || ''
  return `${pick('year')}-${pick('month')}-${pick('day')} ${pick('hour')}:${pick('minute')}`
}

function formatSize(bytes: number): string {
  const n = Number(bytes)
  if (!Number.isFinite(n) || n < 0) return '-'
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / (1024 * 1024)).toFixed(2)} MB`
}

const segmentCountText = computed(() => {
  const n = detail.value?.segmentCount
  return typeof n === 'number' && Number.isFinite(n) ? `${n} 句` : '-'
})

const segments = computed<TranscriptSegment[]>(() => detail.value?.segments || [])

const hasCurrent = computed(() => {
  const c = detail.value?.current
  return Boolean(c && (c.text || c.opti_text || c.en_text))
})

const currentText = computed(() => {
  const c = detail.value?.current
  return c ? c.opti_text || c.text || '' : ''
})

const currentEn = computed(() => detail.value?.current?.en_text || '')

const currentTime = computed(() => {
  const c = detail.value?.current
  if (!c) return ''
  return `${c.start || '?'} – ${c.end || '?'}`
})

const activeFullText = computed(() => {
  if (!detail.value) return ''
  return tab.value === 'zh' ? detail.value.fullTextZh || '' : detail.value.fullTextEn || ''
})

const segmentsToggleLabel = computed(() =>
  showSegments.value ? '收起逐句' : `展开逐句（${segments.value.length} 条）`,
)

const downloadUrl = computed(() =>
  selected.value
    ? `/backend/api/houtai/transcript?date=${encodeURIComponent(selected.value)}&download=1`
    : '#',
)

// ===== 请求与状态流转 =====
function statusOf(err: any): number {
  const code = Number(err?.statusCode ?? err?.status ?? err?.response?.status ?? 0)
  return Number.isFinite(code) ? code : 0
}

function retryAfterOf(err: any): number {
  try {
    const headers = err?.response?.headers
    const raw =
      typeof headers?.get === 'function' ? headers.get('retry-after') : headers?.['retry-after']
    const n = Number(raw)
    return Number.isFinite(n) && n > 0 ? Math.ceil(n) : 0
  } catch {
    return 0
  }
}

function resetAdminData() {
  detailSeq += 1 // 作废 in-flight 详情请求
  items.value = []
  listLoading.value = false
  listError.value = ''
  selected.value = ''
  detail.value = null
  detailLoading.value = false
  detailError.value = ''
  tab.value = 'zh'
  showSegments.value = false
  confirmClear.value = false
  clearing.value = false
  notice.value = null
  // 复位讲道提纲全部状态并回存档标签
  mainTab.value = 'archive'
  outlineSeq += 1 // 作废 in-flight 提纲请求
  outlineDate.value = ''
  outlineDoc.value = null
  outlineMissing.value = []
  outlineRaw.value = ''
  outlineLoading.value = false
  outlineError.value = ''
  extractBusy.value = false
  extractError.value = ''
  syncBusy.value = false
  confirmSync.value = false
  hymnalNoInput.value = ''
  outlineNotice.value = null
}

function goToLogin() {
  loggedIn.value = false
  account.value = ''
  password.value = ''
  loginError.value = ''
  resetAdminData()
}

// 401(会话过期/密码被改)与 503(密码被清空)统一回登录/未配置态
function handleAuthFailure(err: any): boolean {
  const code = statusOf(err)
  if (code === 401) {
    goToLogin()
    return true
  }
  if (code === 503) {
    goToLogin()
    configured.value = false
    return true
  }
  return false
}

async function loadSession() {
  checking.value = true
  sessionError.value = false
  try {
    const data: any = await $fetch('/backend/api/houtai/session')
    configured.value = Boolean(data?.configured)
    loggedIn.value = Boolean(data?.loggedIn)
    if (loggedIn.value) await Promise.all([loadList(), loadOutline()])
  } catch {
    sessionError.value = true
  } finally {
    checking.value = false
  }
}

async function submitLogin() {
  if (loginBusy.value) return
  if (!password.value) {
    loginError.value = '请输入密码'
    return
  }
  loginBusy.value = true
  loginError.value = ''
  try {
    await $fetch('/backend/api/houtai/login', {
      method: 'POST',
      // 按普通登录形态提交账号+密码; 账号可留空, 非空时后端会判错
      body: { username: account.value, password: password.value },
    })
    account.value = ''
    password.value = ''
    loggedIn.value = true
    await Promise.all([loadList(), loadOutline()])
  } catch (e: any) {
    const code = statusOf(e)
    if (code === 401) {
      loginError.value = '账号或密码错误，请重试'
    } else if (code === 429) {
      const retryAfter = retryAfterOf(e)
      loginError.value = retryAfter
        ? `尝试次数过多，请 ${retryAfter} 秒后再试`
        : '尝试次数过多，请稍后再试'
    } else if (code === 503) {
      configured.value = false
    } else if (code === 400) {
      loginError.value = '请求无效，请刷新页面后重试'
    } else if (!code) {
      loginError.value = '网络异常，无法连接后台服务，请稍后重试'
    } else {
      loginError.value = '登录失败，请稍后重试'
    }
  } finally {
    loginBusy.value = false
  }
}

async function logout() {
  if (loggingOut.value) return
  loggingOut.value = true
  try {
    await $fetch('/backend/api/houtai/logout', { method: 'POST' })
  } catch {
    // 登出接口失败也回登录态: 页面不保留任何已登录数据
  } finally {
    loggingOut.value = false
    goToLogin()
  }
}

async function loadList() {
  listLoading.value = true
  listError.value = ''
  try {
    const data: any = await $fetch('/backend/api/houtai/transcripts')
    items.value = Array.isArray(data?.items) ? data.items : []
  } catch (e: any) {
    if (handleAuthFailure(e)) return
    listError.value = '存档列表加载失败，请稍后重试'
  } finally {
    listLoading.value = false
  }
}

async function openDetail(date: string) {
  if (!date) return
  const seq = ++detailSeq
  selected.value = date
  detail.value = null
  detailError.value = ''
  detailLoading.value = true
  tab.value = 'zh'
  showSegments.value = false
  try {
    const data: any = await $fetch('/backend/api/houtai/transcript', { query: { date } })
    if (seq !== detailSeq) return
    if (!data || typeof data !== 'object') throw new Error('invalid transcript payload')
    detail.value = {
      ...data,
      segments: Array.isArray(data.segments) ? data.segments : [],
    }
  } catch (e: any) {
    if (seq !== detailSeq) return
    if (handleAuthFailure(e)) return
    const code = statusOf(e)
    if (code === 400) {
      detailError.value = '存档日期无效。'
    } else if (code === 404) {
      detailError.value = '该日期的存档不存在，可能已被删除。'
    } else if (code === 500) {
      detailError.value = '存档读取失败，文件可能已损坏。'
    } else if (!code) {
      detailError.value = '网络异常，无法加载存档，请稍后重试。'
    } else {
      detailError.value = '存档加载失败，请稍后重试。'
    }
  } finally {
    if (seq === detailSeq) detailLoading.value = false
  }
}

function cancelClear() {
  confirmClear.value = false
}

function beginClearConfirm() {
  notice.value = null
  confirmClear.value = true
}

async function doClear() {
  if (clearing.value) return
  clearing.value = true
  confirmClear.value = false
  notice.value = null
  try {
    await $fetch('/backend/api/houtai/clear', { method: 'POST' })
    notice.value = { type: 'ok', text: '已清空当前字幕' }
  } catch (e: any) {
    if (handleAuthFailure(e)) return
    notice.value = { type: 'err', text: '清空失败，请稍后重试' }
  } finally {
    clearing.value = false
  }
}

// ===== 讲道提纲: 加载 / 提取 / 同步 =====

// dateArg 省略 → 服务端返回 defaultDate(未来最近周日, 上海口径)
async function loadOutline(dateArg?: string) {
  const seq = ++outlineSeq
  outlineLoading.value = true
  outlineError.value = ''
  try {
    const data: any = await $fetch(
      '/backend/api/houtai/outline',
      dateArg ? { query: { date: dateArg } } : undefined,
    )
    if (seq !== outlineSeq) return
    if (!data || typeof data !== 'object') throw new Error('invalid outline payload')
    outlineDate.value = dateArg || (typeof data.defaultDate === 'string' ? data.defaultDate : '')
    outlineDoc.value = data.outline || null
    outlineMissing.value = Array.isArray(data.missing) ? data.missing : []
    outlineRaw.value = data.outline?.rawText || ''
    extractError.value = ''
    confirmSync.value = false
    hymnalNoInput.value = ''
  } catch (e: any) {
    if (seq !== outlineSeq) return
    if (handleAuthFailure(e)) return
    const code = statusOf(e)
    if (code === 400) {
      outlineError.value = '提纲日期无效。'
    } else if (code === 500) {
      outlineError.value = '提纲读取失败，文件可能已损坏。'
    } else if (!code) {
      outlineError.value = '网络异常，无法加载提纲，请稍后重试。'
    } else {
      outlineError.value = '提纲加载失败，请稍后重试。'
    }
  } finally {
    if (seq === outlineSeq) outlineLoading.value = false
  }
}

function onOutlineDateChange() {
  if (!outlineDate.value) return
  outlineNotice.value = null
  loadOutline(outlineDate.value)
}

// 全量重提取: 输入框文本是唯一真相源, 补充后再次点击即整体覆盖字段
async function doExtract() {
  if (extractBusy.value) return
  const date = outlineDate.value
  const text = outlineRaw.value
  if (!date || !text.trim()) return
  const seq = ++outlineSeq
  extractBusy.value = true
  extractError.value = ''
  outlineNotice.value = null
  try {
    const data: any = await $fetch('/backend/api/houtai/outline/extract', {
      method: 'POST',
      body: { date, text },
    })
    if (seq !== outlineSeq) return
    if (!data || typeof data !== 'object') throw new Error('invalid extract payload')
    outlineDoc.value = data.outline || null
    outlineMissing.value = Array.isArray(data.missing) ? data.missing : []
    outlineRaw.value = data.outline?.rawText ?? text
    confirmSync.value = false
    hymnalNoInput.value = ''
  } catch (e: any) {
    if (seq !== outlineSeq) return
    if (handleAuthFailure(e)) return
    const code = statusOf(e)
    if (code === 400) {
      extractError.value = '提纲内容或日期无效'
    } else if (code === 502) {
      extractError.value = 'AI 提取失败，请稍后重试'
    } else if (code === 500) {
      extractError.value = '提取结果保存失败，请稍后重试'
    } else if (!code) {
      extractError.value = '网络异常，无法连接后台服务，请稍后重试'
    } else {
      extractError.value = '提取失败，请稍后重试'
    }
  } finally {
    // busy 归属本次请求本身, 与视图序号无关(过期响应也要复位按钮)
    extractBusy.value = false
  }
}

function beginSyncConfirm() {
  extractError.value = ''
  outlineNotice.value = null
  confirmSync.value = true
}

function cancelSyncConfirm() {
  confirmSync.value = false
}

async function doSync() {
  if (syncBusy.value) return
  const date = outlineDate.value
  if (!date) return
  const hymnalNo = hymnalNoInput.value.trim()
  if (hymnalNo && !/^\d{1,6}$/.test(hymnalNo)) {
    outlineNotice.value = { type: 'err', text: '诗歌编号只能是数字' }
    return
  }
  syncBusy.value = true
  confirmSync.value = false
  outlineNotice.value = null
  try {
    const data: any = await $fetch('/backend/api/houtai/outline/sync', {
      method: 'POST',
      // hymnalNo 仅在有值时携带: 手动覆盖本次同步的诗歌 iframe 序号, 不落盘
      body: { date, ...(hymnalNo ? { hymnalNo } : {}) },
    })
    const modified = data?.wp?.modified
    const hymnalPart = data?.hymnalNo ? `，诗歌编号 ${data.hymnalNo}（手动）` : ''
    // 回读权威 syncedAt/wpModified(GET), 成功提示保留不被 loadOutline 清掉
    await loadOutline(date)
    if (loggedIn.value) {
      outlineNotice.value = {
        type: 'ok',
        text: `已同步到网站（WP 修改时间 ${modified || '未知'}${hymnalPart}）`,
      }
    }
  } catch (e: any) {
    // sync 的 503 wp_not_configured 与后台未配置的 503 同码不同义, 先按错误体区分再走统一登出
    if (e?.data?.error === 'wp_not_configured') {
      outlineNotice.value = { type: 'err', text: '未配置网站凭据' }
      return
    }
    if (handleAuthFailure(e)) return
    const code = statusOf(e)
    if (code === 400) {
      if (e?.data?.error === 'invalid_hymnal_no') {
        outlineNotice.value = { type: 'err', text: '诗歌编号只能是数字' }
      } else {
        outlineNotice.value = { type: 'err', text: '提纲尚不完整，请先补全必填字段' }
      }
    } else if (code === 404) {
      outlineNotice.value = { type: 'err', text: '该日期还没有提纲草稿' }
    } else if (code === 502) {
      outlineNotice.value = { type: 'err', text: '同步失败，请稍后重试' }
    } else if (!code) {
      outlineNotice.value = { type: 'err', text: '网络异常，无法连接后台服务，请稍后重试' }
    } else {
      outlineNotice.value = { type: 'err', text: '同步失败，请稍后重试' }
    }
  } finally {
    syncBusy.value = false
  }
}

onMounted(loadSession)
</script>

<template>
  <div class="admin-page">
    <main class="container">
      <!-- 初次 session 探测 -->
      <section v-if="checking" class="card state-card" aria-live="polite">
        <h1 class="page-title">livetrans 后台</h1>
        <p class="state-text">正在检查登录状态…</p>
      </section>

      <!-- session 请求本身失败(网络/500) -->
      <section v-else-if="sessionError" class="card state-card" role="alert">
        <h1 class="page-title">livetrans 后台</h1>
        <p class="state-text">无法连接后台服务</p>
        <p class="state-hint">请检查网络后重试。</p>
        <button type="button" class="btn primary" @click="loadSession">重试</button>
      </section>

      <!-- 未配置登录参数 -->
      <section v-else-if="!configured" class="card state-card">
        <h1 class="page-title">livetrans 后台</h1>
        <p class="state-text">后台未配置登录参数</p>
        <p class="state-hint">请先在服务器环境变量中配置后台登录参数。</p>
      </section>

      <!-- 登录表单(回车提交) -->
      <section v-else-if="!loggedIn" class="card state-card">
        <h1 class="page-title">livetrans 后台</h1>
        <p class="state-hint">请输入账号和密码登录。</p>
        <form class="login-form" @submit.prevent="submitLogin">
          <label class="field-label" for="admin-account">账号</label>
          <input
            id="admin-account"
            v-model="account"
            class="text-input"
            type="text"
            name="username"
            autocomplete="username"
            :disabled="loginBusy"
          />
          <label class="field-label" for="admin-password">密码</label>
          <input
            id="admin-password"
            v-model="password"
            class="text-input"
            type="password"
            name="password"
            autocomplete="current-password"
            :disabled="loginBusy"
            required
          />
          <p v-if="loginError" class="form-error" role="alert">{{ loginError }}</p>
          <button type="submit" class="btn primary" :disabled="loginBusy">
            {{ loginBusy ? '登录中…' : '登录' }}
          </button>
        </form>
      </section>

      <!-- 已登录面板 -->
      <template v-else>
        <header class="topbar">
          <div>
            <h1 class="page-title">livetrans 后台</h1>
            <p class="page-sub">主日字幕存档、讲道提纲与清空字幕</p>
          </div>
          <button type="button" class="btn" :disabled="loggingOut" @click="logout">
            {{ loggingOut ? '登出中…' : '登出' }}
          </button>
        </header>

        <!-- 页面级标签: 字幕存档 | 讲道提纲 -->
        <div class="tabs main-tabs" role="tablist" aria-label="后台功能区">
          <button
            type="button"
            class="tab"
            role="tab"
            :class="{ active: mainTab === 'archive' }"
            :aria-selected="mainTab === 'archive'"
            @click="mainTab = 'archive'"
          >
            字幕存档
          </button>
          <button
            type="button"
            class="tab"
            role="tab"
            :class="{ active: mainTab === 'outline' }"
            :aria-selected="mainTab === 'outline'"
            @click="mainTab = 'outline'"
          >
            讲道提纲
          </button>
        </div>

        <template v-if="mainTab === 'archive'">
        <div class="dashboard-grid">
          <!-- 存档列表 -->
          <section class="card" aria-labelledby="archive-title">
            <div class="card-head">
              <h2 id="archive-title" class="card-title">字幕存档</h2>
              <button type="button" class="btn small" :disabled="listLoading" @click="loadList">
                刷新
              </button>
            </div>
            <p v-if="listLoading" class="hint" aria-live="polite">加载中…</p>
            <p v-else-if="listError" class="form-error" role="alert">{{ listError }}</p>
            <p v-else-if="!items.length" class="hint">暂无存档</p>
            <ul v-else class="archive-list">
              <li v-for="item in items" :key="item.date">
                <button
                  type="button"
                  class="archive-row"
                  :class="{ active: selected === item.date }"
                  :aria-current="selected === item.date ? 'true' : undefined"
                  @click="openDetail(item.date)"
                >
                  <span class="archive-date">{{ item.date }}</span>
                  <span class="archive-meta">
                    {{ formatSize(item.size) }} · {{ formatModified(item.modifiedAt) }}
                  </span>
                </button>
              </li>
            </ul>
          </section>

          <!-- 存档详情 -->
          <section class="card" aria-live="polite">
            <h2 class="card-title">存档详情</h2>
            <p v-if="!selected" class="hint">从左侧选择一天的存档查看。</p>
            <p v-else-if="detailLoading" class="hint">加载中…</p>
            <div v-else-if="detailError" class="detail-error" role="alert">
              <p class="form-error">{{ detailError }}</p>
              <button type="button" class="btn" @click="openDetail(selected)">重试</button>
            </div>
            <div v-else-if="detail" class="detail-body">
              <div class="detail-head">
                <h3 class="detail-date">{{ detail.date || selected }}</h3>
                <a class="btn" :href="downloadUrl">下载 JSON</a>
              </div>

              <dl class="meta-grid">
                <div class="meta-item">
                  <dt>存档时间</dt>
                  <dd>{{ detail.savedAt || '-' }}</dd>
                </div>
                <div class="meta-item">
                  <dt>存档原因</dt>
                  <dd>{{ saveReasonLabel(detail.saveReason) }}</dd>
                </div>
                <div class="meta-item">
                  <dt>流状态</dt>
                  <dd>{{ streamStateLabel(detail.streamState) }}</dd>
                </div>
                <div class="meta-item">
                  <dt>句子数量</dt>
                  <dd>{{ segmentCountText }}</dd>
                </div>
              </dl>

              <div class="tabs" role="tablist" aria-label="全文语言">
                <button
                  type="button"
                  class="tab"
                  role="tab"
                  :class="{ active: tab === 'zh' }"
                  :aria-selected="tab === 'zh'"
                  @click="tab = 'zh'"
                >
                  中文
                </button>
                <button
                  type="button"
                  class="tab"
                  role="tab"
                  :class="{ active: tab === 'en' }"
                  :aria-selected="tab === 'en'"
                  @click="tab = 'en'"
                >
                  English
                </button>
              </div>
              <div class="fulltext" role="tabpanel">
                {{ activeFullText || (tab === 'zh' ? '（无中文内容）' : '（无英文内容）') }}
              </div>

              <section v-if="hasCurrent" class="current-box">
                <h4 class="section-title">末尾未确认句</h4>
                <p class="seg-time">{{ currentTime }}</p>
                <p class="seg-text">{{ currentText }}</p>
                <p v-if="currentEn" class="seg-en">{{ currentEn }}</p>
              </section>

              <section v-if="segments.length" class="segments-section">
                <button
                  type="button"
                  class="btn"
                  :aria-expanded="showSegments"
                  @click="showSegments = !showSegments"
                >
                  {{ segmentsToggleLabel }}
                </button>
                <ol v-if="showSegments" class="segment-list">
                  <li v-for="(seg, idx) in segments" :key="seg.id || idx" class="segment">
                    <div class="segment-head">
                      <span class="seg-index">#{{ idx + 1 }}</span>
                      <span class="seg-time">{{ seg.start || '?' }} – {{ seg.end || '?' }}</span>
                    </div>
                    <p class="seg-text">{{ seg.opti_text || seg.text || '（空）' }}</p>
                    <p v-if="seg.en_text" class="seg-en">{{ seg.en_text }}</p>
                  </li>
                </ol>
              </section>
            </div>
          </section>
        </div>

        <!-- 清空当前字幕(内联二次确认) -->
        <section class="card danger-card" aria-labelledby="clear-title">
          <h2 id="clear-title" class="card-title">清空当前字幕</h2>
          <p class="hint">仅清空页面实时显示的字幕内容，不影响已保存的历史存档。</p>
          <button
            v-if="!confirmClear"
            type="button"
            class="btn danger"
            :disabled="clearing"
            @click="beginClearConfirm"
          >
            清空当前字幕
          </button>
          <div v-else class="confirm-row">
            <p class="confirm-text">确定要清空当前字幕吗？此操作不可撤销。</p>
            <div class="confirm-actions">
              <button type="button" class="btn danger" :disabled="clearing" @click="doClear">
                {{ clearing ? '清空中…' : '确认清空' }}
              </button>
              <button type="button" class="btn" :disabled="clearing" @click="cancelClear">
                取消
              </button>
            </div>
          </div>
          <p v-if="notice" class="notice" :class="notice.type" role="status">
            {{ notice.text }}
          </p>
        </section>
        </template>

        <!-- 讲道提纲(单栏卡片): 录入提取 → 必填齐全 → 同步到网站 -->
        <section v-else class="card outline-card" aria-labelledby="outline-title">
          <h2 id="outline-title" class="card-title">讲道提纲</h2>
          <p class="hint">
            粘贴中文提纲全文 → AI 提取结构化字段（中英）→ 必填齐全后同步到网站 service-outline
            页面（整页覆盖，可重复同步）。
          </p>

          <div class="outline-date-row">
            <label class="field-label" for="outline-date">日期</label>
            <input
              id="outline-date"
              v-model="outlineDate"
              class="text-input outline-date-input"
              type="date"
              :disabled="outlineLoading"
              @change="onOutlineDateChange"
            />
          </div>

          <p v-if="outlineLoading" class="hint" aria-live="polite">加载中…</p>
          <div v-else-if="outlineError" class="detail-error" role="alert">
            <p class="form-error">{{ outlineError }}</p>
            <button type="button" class="btn" @click="loadOutline(outlineDate || undefined)">
              重试
            </button>
          </div>
          <template v-else>
            <label class="field-label" for="outline-raw">提纲原文</label>
            <textarea
              id="outline-raw"
              v-model="outlineRaw"
              class="outline-textarea"
              rows="10"
              placeholder="在此粘贴中文讲道提纲全文（含经文/诗歌/诗班/讲员/题目与分层要点）…"
              spellcheck="false"
            ></textarea>

            <div class="outline-actions">
              <button
                type="button"
                class="btn primary"
                :disabled="extractBusy || !outlineDate || !outlineRaw.trim()"
                @click="doExtract"
              >
                {{ extractBusy ? 'AI 提取中…' : 'AI 提取' }}
              </button>
              <button
                v-if="!confirmSync"
                type="button"
                class="btn primary"
                :disabled="syncBusy || outlineMissing.length > 0"
                @click="beginSyncConfirm"
              >
                同步到网站
              </button>
            </div>

            <!-- 诗歌 iframe 序号手动覆盖: 留空=自动选号, 仅本次同步生效 -->
            <div v-if="outlineDoc && !confirmSync" class="hymnal-no-row">
              <label class="hymnal-no-label" for="hymnal-no">诗歌 iframe 编号</label>
              <input
                id="hymnal-no"
                v-model="hymnalNoInput"
                class="hymnal-no-input"
                type="text"
                inputmode="numeric"
                autocomplete="off"
                :placeholder="autoHymnalNo ? `留空=自动 ${autoHymnalNo}` : '留空=自动'"
              />
            </div>
            <!-- 同步二次确认(同清空按钮交互) -->
            <div v-if="confirmSync" class="confirm-row outline-sync-confirm">
              <p class="confirm-text">
                确定把 {{ outlineDate }} 的提纲同步到网站 service-outline 页面吗？将整页覆盖现有内容。
              </p>
              <div class="confirm-actions">
                <button type="button" class="btn primary" :disabled="syncBusy" @click="doSync">
                  {{ syncBusy ? '同步中…' : '确认同步' }}
                </button>
                <button type="button" class="btn" :disabled="syncBusy" @click="cancelSyncConfirm">
                  取消
                </button>
              </div>
            </div>

            <p v-if="extractError" class="form-error" role="alert">{{ extractError }}</p>
            <p v-if="outlineNotice" class="notice" :class="outlineNotice.type" role="status">
              {{ outlineNotice.text }}
            </p>

            <!-- 必填缺失: 全程只取服务端响应, 红色列出 -->
            <div v-if="outlineMissing.length" class="outline-missing" role="alert">
              <p class="outline-missing-title">
                还缺 {{ outlineMissing.length }} 项必填内容：{{ missingLabelsText }}
              </p>
              <p class="hint">请在上方输入框补充后再次点击 AI 提取。</p>
            </div>

            <!-- 提取结果: 中英字段 + 要点树(展示级编号) + AI 问题 -->
            <section v-if="outlineDoc" class="outline-result" aria-live="polite">
              <div class="outline-result-head">
                <h3 class="section-title">提取结果</h3>
                <p class="outline-stamp">
                  提取时间：{{ outlineDoc.extractedAt }}
                  <template v-if="outlineDoc.syncedAt"> · 上次同步：{{ outlineDoc.syncedAt }}</template>
                  <template v-if="outlineDoc.wpModified"> · WP 修改：{{ outlineDoc.wpModified }}</template>
                </p>
              </div>
              <div class="outline-lang-grid">
                <div v-for="lang in outlineLangBlocks" :key="lang.key" class="outline-lang">
                  <h4>{{ lang.heading }}</h4>
                  <dl class="outline-fields">
                    <div v-for="[label, value] in lang.rows" :key="label" class="meta-item">
                      <dt>{{ label }}</dt>
                      <dd>{{ value || '—' }}</dd>
                    </div>
                  </dl>
                  <ul v-if="lang.points.length" class="point-tree">
                    <li
                      v-for="(pt, idx) in lang.points"
                      :key="idx"
                      :style="{ paddingLeft: (pt.level - 1) * 18 + 'px' }"
                    >
                      <span class="pt-num">{{ pt.label }}</span>{{ pt.text }}
                    </li>
                  </ul>
                </div>
              </div>
              <div v-if="outlineDoc.questionEn" class="outline-question">
                <h4 class="section-title">AI 预备问题</h4>
                <p class="outline-question-text">{{ outlineDoc.questionEn }}</p>
              </div>
            </section>
          </template>
        </section>
      </template>
    </main>
  </div>
</template>

<style scoped>
.admin-page {
  min-height: 100vh;
  background: #f3f5f9;
  color: #1f2937;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
    "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  font-size: 15px;
  line-height: 1.6;
}

.container {
  max-width: 980px;
  margin: 0 auto;
  padding: 28px 16px 64px;
}

.page-title {
  margin: 0;
  font-size: 22px;
  font-weight: 700;
  color: #111827;
}

.page-sub {
  margin: 4px 0 0;
  color: #6b7280;
  font-size: 13px;
}

.card {
  background: #fff;
  border: 1px solid #e5e7eb;
  border-radius: 12px;
  padding: 20px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
}

.state-card {
  max-width: 420px;
  margin: 8vh auto 0;
  text-align: center;
}

.state-card .page-title {
  margin-bottom: 14px;
}

.state-text {
  margin: 0 0 6px;
  font-size: 16px;
  font-weight: 600;
}

.state-hint {
  margin: 0 0 18px;
  color: #6b7280;
  font-size: 13px;
}

.login-form {
  margin-top: 4px;
  text-align: left;
}

.field-label {
  display: block;
  margin-bottom: 6px;
  font-size: 13px;
  font-weight: 600;
  color: #374151;
}

.text-input {
  box-sizing: border-box;
  width: 100%;
  padding: 9px 12px;
  border: 1px solid #d1d5db;
  border-radius: 8px;
  background: #fff;
  color: #111827;
  font-family: inherit;
  font-size: 15px;
}

.text-input:focus {
  border-color: #2563eb;
  outline: none;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
}

.login-form .btn {
  width: 100%;
  margin-top: 14px;
}

.form-error {
  margin: 8px 0 0;
  color: #b91c1c;
  font-size: 13px;
}

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 8px 14px;
  border: 1px solid #d1d5db;
  border-radius: 8px;
  background: #fff;
  color: #374151;
  font-family: inherit;
  font-size: 14px;
  font-weight: 500;
  line-height: 1.4;
  text-decoration: none;
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.btn:hover:not(:disabled) {
  background: #f3f4f6;
  border-color: #9ca3af;
}

.btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.btn.primary {
  background: #2563eb;
  border-color: #2563eb;
  color: #fff;
}

.btn.primary:hover:not(:disabled) {
  background: #1d4ed8;
  border-color: #1d4ed8;
}

.btn.danger {
  background: #dc2626;
  border-color: #dc2626;
  color: #fff;
}

.btn.danger:hover:not(:disabled) {
  background: #b91c1c;
  border-color: #b91c1c;
}

.btn.small {
  padding: 4px 10px;
  font-size: 13px;
}

.btn:focus-visible,
.text-input:focus-visible,
.archive-row:focus-visible,
.tab:focus-visible {
  outline: 2px solid #2563eb;
  outline-offset: 2px;
}

.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 18px;
}

.dashboard-grid {
  display: grid;
  grid-template-columns: 320px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}

.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 12px;
}

.card-title {
  margin: 0 0 12px;
  font-size: 16px;
  font-weight: 700;
  color: #111827;
}

.card-head .card-title {
  margin-bottom: 0;
}

.hint {
  margin: 8px 0;
  color: #6b7280;
  font-size: 13px;
}

.archive-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 60vh;
  margin: 0;
  padding: 0;
  list-style: none;
  overflow: auto;
}

.archive-row {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  width: 100%;
  padding: 10px 12px;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
  background: #fff;
  font-family: inherit;
  text-align: left;
  cursor: pointer;
}

.archive-row:hover {
  background: #f9fafb;
  border-color: #d1d5db;
}

.archive-row.active {
  background: #eff6ff;
  border-color: #2563eb;
}

.archive-date {
  color: #111827;
  font-size: 14px;
  font-weight: 600;
}

.archive-meta {
  color: #6b7280;
  font-size: 12px;
}

.detail-error {
  margin-top: 4px;
}

.detail-error .btn {
  margin-top: 10px;
}

.detail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin: 4px 0 14px;
}

.detail-date {
  margin: 0;
  font-size: 18px;
  font-weight: 700;
}

.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
  margin: 0 0 16px;
}

.meta-item {
  padding: 8px 10px;
  border: 1px solid #eef0f3;
  border-radius: 8px;
  background: #f9fafb;
}

.meta-item dt {
  margin-bottom: 2px;
  color: #6b7280;
  font-size: 12px;
}

.meta-item dd {
  margin: 0;
  color: #111827;
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.tabs {
  display: inline-flex;
  gap: 4px;
  margin-bottom: 12px;
  padding: 4px;
  border-radius: 8px;
  background: #f3f4f6;
}

.tab {
  padding: 6px 16px;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: #4b5563;
  font-family: inherit;
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
}

.tab:hover {
  color: #111827;
}

.tab.active {
  background: #fff;
  color: #111827;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.08);
}

.fulltext {
  max-height: 56vh;
  padding: 14px;
  overflow: auto;
  border: 1px solid #eef0f3;
  border-radius: 8px;
  background: #fafafa;
  color: #1f2937;
  font-size: 14px;
  line-height: 1.8;
  white-space: pre-wrap;
  word-break: break-word;
  overflow-wrap: anywhere;
}

.section-title {
  margin: 0 0 8px;
  font-size: 15px;
  font-weight: 700;
}

.current-box {
  margin-top: 16px;
  padding: 12px 14px;
  border: 1px dashed #d1d5db;
  border-radius: 8px;
  background: #fffbeb;
}

.segments-section {
  margin-top: 16px;
}

.segment-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
  max-height: 60vh;
  margin: 12px 0 0;
  padding: 0;
  list-style: none;
  overflow: auto;
}

.segment {
  padding: 10px 12px;
  border: 1px solid #eef0f3;
  border-radius: 8px;
  background: #fff;
}

.segment-head {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 4px;
}

.seg-index {
  color: #2563eb;
  font-size: 12px;
  font-weight: 600;
}

.seg-time {
  color: #6b7280;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}

.seg-text {
  margin: 0;
  color: #111827;
  font-size: 14px;
  white-space: pre-wrap;
  word-break: break-word;
}

.seg-en {
  margin: 4px 0 0;
  color: #4b5563;
  font-size: 13px;
  white-space: pre-wrap;
  word-break: break-word;
}

.danger-card {
  margin-top: 16px;
}

.confirm-row {
  margin-top: 4px;
}

.confirm-text {
  margin: 0 0 10px;
  color: #92400e;
  font-size: 14px;
}

.confirm-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.notice {
  margin: 12px 0 0;
  font-size: 14px;
  font-weight: 500;
}

.notice.ok {
  color: #047857;
}

.notice.err {
  color: #b91c1c;
}

/* ===== 讲道提纲 ===== */
.main-tabs {
  margin-bottom: 16px;
}

.outline-date-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}

.outline-date-row .field-label {
  margin-bottom: 0;
  white-space: nowrap;
}

.outline-date-input {
  width: auto;
  min-width: 160px;
}

.outline-textarea {
  box-sizing: border-box;
  width: 100%;
  min-height: 220px;
  padding: 10px 12px;
  border: 1px solid #d1d5db;
  border-radius: 8px;
  background: #fff;
  color: #111827;
  font-family: inherit;
  font-size: 14px;
  line-height: 1.7;
  resize: vertical;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.outline-textarea:focus {
  border-color: #2563eb;
  outline: none;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
}

.outline-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  gap: 10px;
  margin-top: 12px;
}

.outline-sync-confirm {
  flex-basis: 100%;
}

.hymnal-no-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 8px 0 4px;
}

.hymnal-no-label {
  color: #374151;
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
}

.hymnal-no-input {
  box-sizing: border-box;
  width: 140px;
  padding: 6px 10px;
  border: 1px solid #d1d5db;
  border-radius: 8px;
  background: #fff;
  color: #111827;
  font-family: inherit;
  font-size: 14px;
}

.hymnal-no-input:focus {
  border-color: #2563eb;
  outline: none;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
}

.outline-missing {
  margin-top: 14px;
  padding: 12px 14px;
  border: 1px solid #fecaca;
  border-radius: 8px;
  background: #fef2f2;
}

.outline-missing-title {
  margin: 0;
  color: #b91c1c;
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.outline-missing .hint {
  margin: 4px 0 0;
}

.outline-result {
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid #eef0f3;
}

.outline-result-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 12px;
  margin-bottom: 10px;
}

.outline-stamp {
  margin: 0;
  color: #6b7280;
  font-size: 12px;
}

.outline-lang-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}

.outline-lang {
  padding: 12px 14px;
  border: 1px solid #eef0f3;
  border-radius: 8px;
  background: #fafafa;
  min-width: 0;
}

.outline-lang h4 {
  margin: 0 0 8px;
  font-size: 14px;
  font-weight: 700;
}

.outline-fields {
  display: grid;
  gap: 6px;
  margin: 0;
}

.point-tree {
  margin: 10px 0 0;
  padding: 0;
  list-style: none;
}

.point-tree li {
  margin: 2px 0;
  color: #1f2937;
  font-size: 14px;
  line-height: 1.6;
  word-break: break-word;
  overflow-wrap: anywhere;
}

.pt-num {
  margin-right: 6px;
  color: #2563eb;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.outline-question {
  margin-top: 12px;
  padding: 12px 14px;
  border: 1px dashed #d1d5db;
  border-radius: 8px;
  background: #fffbeb;
}

.outline-question .section-title {
  margin-bottom: 4px;
}

.outline-question-text {
  margin: 0;
  color: #1f2937;
  font-size: 14px;
  white-space: pre-wrap;
  word-break: break-word;
}

@media (max-width: 760px) {
  .container {
    padding: 20px 12px 56px;
  }

  .dashboard-grid {
    grid-template-columns: 1fr;
  }

  .topbar {
    flex-wrap: wrap;
  }

  .detail-head {
    flex-wrap: wrap;
  }

  .outline-lang-grid {
    grid-template-columns: 1fr;
  }

  .outline-date-row {
    flex-wrap: wrap;
  }
}
</style>