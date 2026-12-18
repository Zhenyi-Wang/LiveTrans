// 讲道提纲 → WordPress Gutenberg 内容渲染(纯函数, 无 Nitro 依赖, 可独立脚本测试)。
// 骨架基准: docs/superpowers/specs/2026-12-18-wp-page-skeleton.txt(2026-12-18 实抓 Page 4071),
// 分段以 \n\n 连接, 动态值全部 HTML 转义; 编号由本层按层内序号生成(AI 不负责编号, 消除编号错乱)。
import type { OutlineDoc, OutlinePoint } from './outline'

// & < > " ' 五个字符; & 必须最先替换, 避免把前面生成的实体二次转义
export function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

// 序数后缀: 11-13 一律 th, 其余按个位 1→st/2→nd/3→rd
export function ordinalSuffix(n: number): string {
  const m = n % 100
  if (m >= 11 && m <= 13) return 'th'
  switch (n % 10) {
    case 1: return 'st'
    case 2: return 'nd'
    case 3: return 'rd'
    default: return 'th'
  }
}

const MONTHS = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
]

// 页面标题: 'December 20th Service Outline'; 日期非法抛错(调用方已过日历校验)
export function wpOutlineTitle(date: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date)
  if (!m) throw new Error(`invalid outline date: ${date}`)
  const day = Number(m[3])
  return `${MONTHS[Number(m[2]) - 1]} ${day}${ordinalSuffix(day)} Service Outline`
}

// 标准罗马数字(1..3999)
export function romanNumeral(n: number): string {
  const table: Array<[number, string]> = [
    [1000, 'M'], [900, 'CM'], [500, 'D'], [400, 'CD'], [100, 'C'], [90, 'XC'],
    [50, 'L'], [40, 'XL'], [10, 'X'], [9, 'IX'], [5, 'V'], [4, 'IV'], [1, 'I'],
  ]
  let out = ''
  let v = n
  for (const [val, sym] of table) {
    while (v >= val) {
      out += sym
      v -= val
    }
  }
  return out
}

// 1→a..26→z, 27→aa(级联, Excel 列名风格小写)
export function letterIndex(n: number): string {
  let out = ''
  let v = n
  while (v > 0) {
    v -= 1
    out = String.fromCharCode(97 + (v % 26)) + out
    v = Math.floor(v / 26)
  }
  return out
}

// 逐层运行计数编号: L1→I./II.(romanNumeral), L2→1./2., L3→(1)(2), L4→a./b.(letterIndex)
// 计数器随上层序号变化复位(同层连续累加); html=true 时编号与文本都过 escapeHtml
export function renderPointsLines(points: OutlinePoint[], html: boolean): string[] {
  const counters = [0, 0, 0, 0]
  const lines: string[] = []
  for (const pt of points) {
    // 层级钳位 1..4(超出/非法一律压平, LLM 约定深度超 4 压到 4)
    const level = Math.min(4, Math.max(1, Math.trunc(pt.level) || 1))
    counters[level - 1] += 1
    for (let i = level; i < 4; i++) counters[i] = 0
    let num: string
    if (level === 1) num = `${romanNumeral(counters[0])}.`
    else if (level === 2) num = `${counters[1]}.`
    else if (level === 3) num = `(${counters[2]})`
    else num = `${letterIndex(counters[3])}.`
    const text = String(pt.text ?? '')
    lines.push(html ? `${escapeHtml(num)} ${escapeHtml(text)}` : `${num} ${text}`)
  }
  return lines
}

// 赞美诗 iframe 序号: 按 众唱1、献唱1、献唱2、众唱2 顺序扫描槽位,
// 槽位纯数字直接用; 混合条目(如 奇异恩典、398)按 、,，/ 拆分取第一个纯数字段;
// 全部槽位都无数字 → '1'(诗歌页兜底编号)
export function pickHymnalNumber(f: { hymns: string[]; choir: string[] }): string {
  const slots = [f.hymns[0], f.choir[0], f.choir[1], f.hymns[1]]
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

// 固定骨架 7 段(\n\n 连接), 与 wp-page-skeleton.txt 逐段一致:
// realtime iframe → 信息行 → 每个 point 一段 → AI 问题(两段, questionEn 空/纯空白整段跳过)
// → 赞美诗 iframe(?no=手动覆盖或 pickHymnalNumber) → Links(标题段在前, ul 在后) → 结尾空段
export function renderOutlineGutenberg(doc: OutlineDoc, opts?: { hymnalNo?: string }): string {
  const en = doc.fields.en
  // 诗歌 iframe 序号: 手动覆盖纯数字时优先(同步接口已校验, 此处再兜底), 否则自动选号
  const manualNo = typeof opts?.hymnalNo === 'string' ? opts.hymnalNo.trim() : ''
  const hymnalNo = /^\d+$/.test(manualNo) ? manualNo : pickHymnalNumber(en)
  const segments: string[] = []

  // 1. realtime iframe
  segments.push(
    '<!-- wp:html -->\n' +
    '<iframe src="https://realtime.hainingchurch.cn/" style="width:100%; height:500px; border-radius: 8px; box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);"></iframe>\n' +
    '<!-- /wp:html -->',
  )

  // 2. 信息行(五个值全转义)
  segments.push(
    '<!-- wp:paragraph -->\n<p>' +
    `<strong>Scripture:</strong> ${escapeHtml(en.scripture)}<br>` +
    `<strong>Hymns:</strong> ${escapeHtml(en.hymns.join(', '))}<br>` +
    `<strong>Choir:</strong> ${escapeHtml(en.choir.join(', '))}<br>` +
    `<strong>Speaker:</strong> ${escapeHtml(en.speaker)}<br>` +
    `<strong>Title:</strong> ${escapeHtml(en.title)}</p>\n<!-- /wp:paragraph -->`,
  )

  // 3. 每个 point 一段(编号+文本已转义)
  for (const line of renderPointsLines(en.points, true)) {
    segments.push(`<!-- wp:paragraph -->\n<p>${line}</p>\n<!-- /wp:paragraph -->`)
  }

  // 4. AI 问题: 标题段 + 弯引号引用段(字面 “ ”); questionEn trim 后为空整段跳过
  const question = doc.questionEn.trim()
  if (question) {
    segments.push(
      '<!-- wp:paragraph -->\n<p><em><strong>AI Generated Preparation Question: </strong></em></p>\n<!-- /wp:paragraph -->',
    )
    segments.push(
      `<!-- wp:paragraph -->\n<p>“${escapeHtml(question)}”</p>\n<!-- /wp:paragraph -->`,
    )
  }

  // 5. 赞美诗 iframe(?no=手动覆盖优先, 否则按众唱/献唱顺序自动选号, 全无数字兜底 1)
  segments.push(
    '<!-- wp:html -->\n' +
    `<iframe src="https://www.hainingchurch.cn/public-access/hymnal/?no=${escapeHtml(hymnalNo)}" style="width:100%; height:600px; border-radius: 8px; box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);"></iframe>\n` +
    '<!-- /wp:html -->',
  )

  // 6. Links(顺序按 skeleton: 标题段在前, ul 在后; 两行 li 固定)
  segments.push(
    '<p><strong><em>Links</em></strong></p>\n<ul>\n' +
    '<li><em><a href="https://realtime.hainingchurch.cn/" target="about_blank">Live AI Translation (Beta)</a></em></li>\n' +
    '<li><a href="https://www.hainingchurch.cn/public-access/hymnal/" target="about_blank" data-type="page" data-id="3900"><em>Hymnal</em></a></li>\n' +
    '</ul>',
  )

  // 7. 结尾空段
  segments.push('<!-- wp:paragraph -->\n<p></p>\n<!-- /wp:paragraph -->')

  return segments.join('\n\n')
}
