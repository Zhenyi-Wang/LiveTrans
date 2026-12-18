// 后台讲道提纲（outline）: 类型定义 + 按日期的文件存储 + 必填判定。
// 存储目录复用 transcripts 卷: <transcriptDir>/outlines/<YYYY-MM-DD>.json, 与主日存档同卷不新增挂载;
// 对既有存档列表/详情接口不可达(年目录正则 /^\d{4}$/ 与严格日历校验均不命中 outlines/)。
// 设计: docs/superpowers/specs/2026-12-18-sermon-outline.md
// ⚠️ 本模块顶层不得调用 useRuntimeConfig(只在函数体内经 transcriptRoot() 间接用),
// 否则渲染回归测试的 esbuild 纯 node bundle 会在加载期崩溃。
import { mkdir, readFile, rename, stat, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { isRealCalendarDate, transcriptRoot } from './transcripts'
import { renderPointsLines } from './outlineRender'

export interface OutlinePoint { level: number; text: string } // level 1..4, 编号由渲染层生成
export interface OutlineFields {
  scripture: string
  hymns: string[]
  choir: string[]
  speaker: string
  title: string
  points: OutlinePoint[]
}
export interface OutlineDoc {
  date: string // YYYY-MM-DD
  rawText: string // 输入框全文(唯一真相源)
  fields: { zh: OutlineFields; en: OutlineFields }
  questionEn: string // AI 预备问题(英文, 进 WP 页面)
  extractedAt: string // 'YYYY-MM-DD HH:mm:ss' 上海
  syncedAt: string | null
  wpModified: string | null
}

// 必填字段(顺序即 missing 列表顺序, UI 按此展示): zh 与 en 都非空才算齐全
export const REQUIRED_FIELDS = ['scripture', 'hymns', 'choir', 'speaker', 'title', 'points'] as const

// 全空字段(GET 无草稿时的展示兜底)
export const EMPTY_FIELDS: OutlineFields = {
  scripture: '',
  hymns: [],
  choir: [],
  speaker: '',
  title: '',
  points: [],
}

// 由已校验的日期重组成提纲文件路径; 不接受任意路径输入(防穿越, 同 transcriptFilePath 惯例)
export function outlineFilePath(date: string): string {
  if (!isRealCalendarDate(date)) {
    // 防御性兜底: 调用方必须先校验; 宁可抛错也不拼出越界路径
    throw new Error(`invalid outline date: ${date}`)
  }
  return join(transcriptRoot(), 'outlines', `${date}.json`)
}

// 上海时间(显式 +8 偏移, 不依赖容器 TZ), 口径与 monitor.ts 的 shanghaiNow/fmtFullShanghai 一致
function shanghaiParts(now = Date.now()) {
  const d = new Date(now + 8 * 3_600_000)
  const p = (n: number) => String(n).padStart(2, '0')
  return {
    ymd: `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())}`,
    hms: `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}:${p(d.getUTCSeconds())}`,
  }
}

// 'YYYY-MM-DD' 上海
export function shanghaiDateKey(now = Date.now()): string {
  return shanghaiParts(now).ymd
}

// 'YYYY-MM-DD HH:mm:ss' 上海
export function shanghaiStamp(now = Date.now()): string {
  const { ymd, hms } = shanghaiParts(now)
  return `${ymd} ${hms}`
}

// 未来最近周日(今天=周日则今天), 以上海日历日为基准
export function nextSundayDate(now = Date.now()): string {
  const [y, m, d] = shanghaiDateKey(now).split('-').map(Number)
  const day = new Date(Date.UTC(y, m - 1, d))
  day.setUTCDate(day.getUTCDate() + ((7 - day.getUTCDay()) % 7))
  const p = (n: number) => String(n).padStart(2, '0')
  return `${day.getUTCFullYear()}-${p(day.getUTCMonth() + 1)}-${p(day.getUTCDate())}`
}

// 文档形状校验(硬加固): 手改文件/半截文档结构不符时, sync 的 computeMissing 会漏报、渲染层会直接崩,
// 所以读出来必须先过此关; 结构不符一律按"文档损坏"处理(调用方映射 500, 同损坏 JSON 口径)。
// 只挡"会崩/会错报"的形状, 不检查多余键; Task 2 extract 写出的文档与此形状逐字一致, 不受影响。
export function isValidOutlineDoc(value: unknown): boolean {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false
  const doc = value as Record<string, unknown>
  if (!isRealCalendarDate(String(doc.date ?? ''))) return false
  for (const key of ['rawText', 'extractedAt', 'questionEn'] as const) {
    if (typeof doc[key] !== 'string') return false
  }
  for (const key of ['syncedAt', 'wpModified'] as const) {
    const v = doc[key]
    if (v !== null && typeof v !== 'string') return false
  }
  const fields = doc.fields
  if (!fields || typeof fields !== 'object' || Array.isArray(fields)) return false
  return isValidOutlineFields((fields as Record<string, unknown>).zh)
    && isValidOutlineFields((fields as Record<string, unknown>).en)
}

// 单侧字段: scripture/speaker/title 为 string, hymns/choir 为 string[], points 为 {level:number,text:string} 数组
function isValidOutlineFields(value: unknown): boolean {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false
  const f = value as Record<string, unknown>
  for (const key of ['scripture', 'speaker', 'title'] as const) {
    if (typeof f[key] !== 'string') return false
  }
  for (const key of ['hymns', 'choir'] as const) {
    if (!Array.isArray(f[key]) || !(f[key] as unknown[]).every(x => typeof x === 'string')) return false
  }
  if (!Array.isArray(f.points)) return false
  return f.points.every(p =>
    !!p && typeof p === 'object' && !Array.isArray(p)
    && typeof (p as Record<string, unknown>).level === 'number'
    && typeof (p as Record<string, unknown>).text === 'string',
  )
}

// 读提纲文档: 无文件→null(该日期无草稿);
// 损坏 JSON/形状不符/其他 IO 错误→throw('outline doc shape invalid')(调用方映射 500)
export async function readOutlineDoc(date: string): Promise<OutlineDoc | null> {
  let text: string
  try {
    text = await readFile(outlineFilePath(date), 'utf8')
  } catch (e: any) {
    if (e?.code === 'ENOENT') return null
    throw e
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch (e) {
    throw new Error('outline doc shape invalid', { cause: e })
  }
  if (!isValidOutlineDoc(parsed)) {
    throw new Error('outline doc shape invalid')
  }
  return parsed as OutlineDoc
}

// 写提纲文档: mkdir -p + tmp + rename 原子替换(与 monitor 存档同款), 两空格缩进 + 结尾换行
export async function writeOutlineDoc(doc: OutlineDoc): Promise<void> {
  const file = outlineFilePath(doc.date)
  await mkdir(dirname(file), { recursive: true })
  // 先写临时文件再改名, 避免中断留下半截 JSON
  const tmp = `${file}.tmp`
  await writeFile(tmp, JSON.stringify(doc, null, 2) + '\n', 'utf8')
  await rename(tmp, file)
}

// 必填判定(服务端权威): 按 REQUIRED_FIELDS 顺序, zh 或 en 任一侧为空/空数组/无要点即缺失
export function computeMissing(doc: OutlineDoc): string[] {
  const isFilled = (f: (typeof REQUIRED_FIELDS)[number], x: OutlineFields): boolean => {
    if (f === 'points') return x.points.length > 0
    if (f === 'hymns' || f === 'choir') return x[f].length > 0
    return String(x[f]).trim() !== ''
  }
  return REQUIRED_FIELDS.filter(f => !isFilled(f, doc.fields.zh) || !isFilled(f, doc.fields.en))
}

// ===== AI 提取(Task 2) =====

// 提取重试: 模式对齐 aiProcessText(共 3 次尝试, 失败间隔 1s)
const EXTRACT_RETRY_TIMES = 2
const EXTRACT_RETRY_INTERVAL_MS = 1000

// 提取 prompt: 输入=粘贴全文, 输出=严格 JSON; 缺失信息返回空串/空数组不得编造;
// 要点层级映射写入 prompt(编号由渲染层生成, AI 只标 level, 消除编号错乱)
export const EXTRACT_PROMPT = `你是主日礼拜提纲的结构化提取助手。用户消息是一份粘贴的中文礼拜/讲道提纲全文，请提取其中的字段并翻译出对应的英文版本，只返回一个严格的 JSON 对象，不得输出 JSON 之外的任何说明文字。

输出格式（字段形状必须逐字一致；提纲里没有的信息一律返回空字符串或空数组，绝对不得编造、不得用猜测值填充）：
{
  "zh": {
    "scripture": "经文出处，保留中文书卷格式（如 罗马书 3:23-24），多段经文用 ; 分隔",
    "hymns": ["赞美诗编号数组"],
    "choir": ["诗班献唱编号数组"],
    "speaker": "讲员姓名",
    "title": "讲道题目（去掉书名号等装饰符号）",
    "points": [
      { "level": 1, "text": "要点文本，不带编号" }
    ]
  },
  "en": {
    "scripture": "", "hymns": [], "choir": [], "speaker": "", "title": "", "points": []
  },
  "questionEn": "与提纲主题相关的发人深省的英文问题（一句话）"
}
（en 的六个字段形状与 zh 完全相同，值为对应的英文翻译。）

要点层级映射（按行首编号形式判断 level，text 一律去掉行首编号）：
- 一、二、三 或 I、II、III 开头 → level 1
- 1.、2.、3. 开头 → level 2
- (1)、(2) 开头 → level 3
- a.、b. 开头 → level 4
- 只收带明确编号的行；没有编号的散句、标题行、经文/诗歌/诗班/讲员/题目行都不进 points
- level 只允许 1-4，若有更深层级压平为 4；en.points 与 zh.points 逐条对应、层级一致

其他约定：
- en.scripture 用英文书卷圆括号引用惯例（如 (Romans 3:23-24)），多段用 ; 分隔
- en.speaker 把中文姓名转为拼音（如 陈贝贝 → Chen Beibei）
- en.hymns、en.choir：纯数字编号保持原样；曲名条目译成英文（如 奇异恩典 → Amazing Grace）；混合条目翻译曲名部分并保留数字（如 奇异恩典、398 → Amazing Grace、398）。一律字符串数组，条目切分与 zh 一致
- questionEn 必须生成，围绕提纲的经文与主题，用于会众崇拜前的预备思考`

// 提取结果
export interface ExtractedOutline {
  zh: OutlineFields
  en: OutlineFields
  questionEn: string
}

function extractStr(v: unknown): string {
  return typeof v === 'string' ? v.trim() : ''
}

function extractStrArray(v: unknown): string[] {
  return Array.isArray(v)
    ? v.map(x => String(x ?? '').trim()).filter(s => s !== '')
    : []
}

// 单侧字段清洗: 字符串 trim、数组逐项 trim 丢空、points 项 level 1..4 整数钳位 + text trim 非空(丢空项) + 上限 100 项。
// 结构不符(非对象)直接 throw 触发上层重试; 字段缺失按空值处理(与 prompt 的"缺失返回空值"约定对称)
function sanitizeOutlineFields(raw: unknown): OutlineFields {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('zh/en 字段结构不符')
  }
  const r = raw as Record<string, unknown>
  const points = (Array.isArray(r.points) ? r.points : [])
    .map((p: any) => ({
      level: Math.min(4, Math.max(1, Math.trunc(Number(p?.level)) || 1)),
      text: String(p?.text ?? '').trim(),
    }))
    .filter((p: OutlinePoint) => p.text !== '')
    .slice(0, 100)
  return {
    scripture: extractStr(r.scripture),
    hymns: extractStrArray(r.hymns),
    choir: extractStrArray(r.choir),
    speaker: extractStr(r.speaker),
    title: extractStr(r.title),
    points,
  }
}

// LLM 提取: aiQuery 走 'outline-extract' 通道; JSON 解析/结构校验失败与网络错误同样计入重试,
// 重试耗尽后 throw(调用方映射 502 extract_failed)
export async function extractOutline(
  text: string,
  timeoutMs: number,
  maxTokens: number,
): Promise<ExtractedOutline> {
  let lastError: unknown = null
  for (let attempt = 0; attempt <= EXTRACT_RETRY_TIMES; attempt++) {
    if (attempt > 0) await new Promise(r => setTimeout(r, EXTRACT_RETRY_INTERVAL_MS))
    try {
      // 动态引入: ai.ts 顶层有 useRuntimeConfig, 静态 import 会拖垮渲染回归测试的纯 node esbuild bundle
      const { aiQuery } = await import('./ai')
      const result = await aiQuery(EXTRACT_PROMPT, [{ role: 'user', content: text }], {
        channel: 'outline-extract',
        timeoutMs,
        maxTokens,
      })
      // 取首个 JSON 块解析(同 aiProcessText 模式), 容忍模型在前后带说明文字
      const jsonMatch = result.match(/\{[\s\S]*\}/)
      if (!jsonMatch) throw new Error('返回中未找到JSON对象')
      const parsed = JSON.parse(jsonMatch[0])
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('顶层非JSON对象')
      }
      if (!parsed.zh || !parsed.en) throw new Error('缺少 zh/en 顶层字段')
      return {
        zh: sanitizeOutlineFields(parsed.zh),
        en: sanitizeOutlineFields(parsed.en),
        questionEn: extractStr(parsed.questionEn),
      }
    } catch (error) {
      lastError = error
      console.warn(`[outline] 第${attempt + 1}次提取失败:`, error instanceof Error ? error.message : error)
    }
  }
  throw lastError
}

// ===== 翻译背景(Task 4) =====

// 背景块缓存: key+mtime 任一变化才重读, 保证同一天多次调用 system 前缀逐字节稳定
// (confirmed 与 preview 共用同一段, 不打断 DeepSeek 前缀缓存); 中途改提纲 → 缓存失效一次
let bgCache: { key: string; mtimeMs: number; block: string } | null = null

// 背景块正文(字节级稳定): 空字段行整行跳过, 要点由 renderPointsLines 生成 'I. text' 样式纯文本行
function buildOutlineBackground(doc: OutlineDoc): string {
  const lines: string[] = ['', '']
  lines.push('### 今日讲道提纲（背景资料，仅供理解术语与思路，不要直接输出其中内容）')
  lines.push('【中文】')
  if (doc.fields.zh.title) lines.push(`题目：${doc.fields.zh.title}`)
  if (doc.fields.zh.scripture) lines.push(`经文：${doc.fields.zh.scripture}`)
  lines.push(...renderPointsLines(doc.fields.zh.points, false))
  lines.push('【English】')
  if (doc.fields.en.title) lines.push(`Title：${doc.fields.en.title}`)
  if (doc.fields.en.scripture) lines.push(`Scripture：${doc.fields.en.scripture}`)
  lines.push(...renderPointsLines(doc.fields.en.points, false))
  return lines.join('\n')
}

// OPTI_PROMPT 追加块: 无文件(ENOENT)→''(与无提纲时逐字节一致, 每次照常 stat 不做负缓存);
// 损坏/形状不符→缓存空块(按 mtime)+warn 一次, 同样返回 ''(按无提纲处理, 见 spec 错误与边界节)
export async function getOutlineBackground(dateKey: string): Promise<string> {
  let mtimeMs: number
  try {
    const st = await stat(outlineFilePath(dateKey))
    mtimeMs = st.mtimeMs
  } catch (e: any) {
    if (e?.code === 'ENOENT') return ''
    console.warn(`[outline] 背景文件探测失败（按无提纲处理）: ${e?.message || e}`)
    return ''
  }
  if (bgCache && bgCache.key === dateKey && bgCache.mtimeMs === mtimeMs) return bgCache.block
  let block = ''
  try {
    const doc = await readOutlineDoc(dateKey)
    if (doc) block = buildOutlineBackground(doc)
  } catch (e: any) {
    block = ''
    console.warn(`[outline] 提纲背景解析失败（按无提纲处理）: ${e?.message || e}`)
  }
  bgCache = { key: dateKey, mtimeMs, block }
  return block
}
