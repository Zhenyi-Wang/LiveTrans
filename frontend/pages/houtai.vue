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

// ===== 页面状态 =====
const checking = ref(true) // 首次 session 探测中
const sessionError = ref(false) // session 请求本身失败(网络/500)
const configured = ref(false) // 后台是否配置了密码
const loggedIn = ref(false)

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

// 详情请求序号: 快速切换不同日期时丢弃过期响应
let detailSeq = 0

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
}

function goToLogin() {
  loggedIn.value = false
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
    if (loggedIn.value) await loadList()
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
            <p class="page-sub">主日字幕存档与清空字幕</p>
          </div>
          <button type="button" class="btn" :disabled="loggingOut" @click="logout">
            {{ loggingOut ? '登出中…' : '登出' }}
          </button>
        </header>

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
}
</style>