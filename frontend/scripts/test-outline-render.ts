// 渲染回归测试: outlineRender / outline 纯层在纯 node 下运行(经 esbuild bundle, 无 Nitro 依赖)。
// 断言含具体期望值; 任一失败打印 期望 vs 实际 并以退出码 1 结束, 全过打印 ALL TESTS PASSED。
// 验证命令见 docs/superpowers/plans/2026-12-18-sermon-outline.md Task 1。
import {
  escapeHtml,
  letterIndex,
  ordinalSuffix,
  pickHymnalNumber,
  renderOutlineGutenberg,
  renderPointsLines,
  romanNumeral,
  wpOutlineTitle,
} from '../server/utils/outlineRender'
import {
  computeMissing,
  EMPTY_FIELDS,
  isValidOutlineDoc,
  nextSundayDate,
  REQUIRED_FIELDS,
  shanghaiDateKey,
} from '../server/utils/outline'
import type { OutlineDoc, OutlinePoint } from '../server/utils/outline'

let failures = 0

function check(name: string, actual: unknown, expected: unknown): void {
  const a = JSON.stringify(actual)
  const e = JSON.stringify(expected)
  if (a === e) {
    console.log(`ok - ${name}`)
  } else {
    failures += 1
    console.error(`FAIL - ${name}\n  期望: ${e}\n  实际: ${a}`)
  }
}

function checkIncludes(name: string, haystack: string, needle: string): void {
  if (haystack.includes(needle)) {
    console.log(`ok - ${name}`)
  } else {
    failures += 1
    console.error(`FAIL - ${name}\n  期望包含: ${JSON.stringify(needle)}\n  实际输出:\n${haystack}`)
  }
}

function checkNotIncludes(name: string, haystack: string, needle: string): void {
  if (!haystack.includes(needle)) {
    console.log(`ok - ${name}`)
  } else {
    failures += 1
    console.error(`FAIL - ${name}\n  期望不包含: ${JSON.stringify(needle)}`)
  }
}

// ===== 完整 fixture(字段形状同 OutlineDoc; 要点含转义字符) =====
const FIXTURE: OutlineDoc = {
  date: '2026-12-20',
  rawText: '（测试原文全文）',
  fields: {
    zh: {
      scripture: '以赛亚书 40:3-5; 马可福音 1:1-4',
      hymns: ['64', '100'],
      choir: ['75', '398'],
      speaker: '李高生',
      title: '预备主的道',
      points: [
        { level: 1, text: '确认称义' },
        { level: 2, text: '宣讲悔改的洗礼' },
      ],
    },
    en: {
      scripture: 'Isaiah 40:3-5; Mark 1:1-4',
      hymns: ['64', '100'],
      choir: ['75', '398'],
      speaker: 'Li Gaosheng',
      title: 'Prepare the Way for the Lord',
      points: [
        { level: 1, text: 'Confirm Justification' },
        { level: 2, text: 'Preaching a Baptism of Repentance' },
        { level: 2, text: 'A Witness of the Bright <Lamp> & "Light"' },
      ],
    },
  },
  questionEn: 'Are the valleys of your emptiness being filled?',
  extractedAt: '2026-12-18 21:00:00',
  syncedAt: null,
  wpModified: null,
}

// ===== 页面标题(序数) =====
check('wpOutlineTitle 20th', wpOutlineTitle('2026-12-20'), 'December 20th Service Outline')
check('wpOutlineTitle 11th', wpOutlineTitle('2026-12-11'), 'December 11th Service Outline')
check('wpOutlineTitle 12th', wpOutlineTitle('2026-12-12'), 'December 12th Service Outline')
check('wpOutlineTitle 13th', wpOutlineTitle('2026-12-13'), 'December 13th Service Outline')
check('wpOutlineTitle 2nd(跨年1月)', wpOutlineTitle('2027-01-02'), 'January 2nd Service Outline')

// ===== ordinalSuffix =====
check('ordinalSuffix(11)', ordinalSuffix(11), 'th')
check('ordinalSuffix(21)', ordinalSuffix(21), 'st')
check('ordinalSuffix(22)', ordinalSuffix(22), 'nd')
check('ordinalSuffix(23)', ordinalSuffix(23), 'rd')
check('ordinalSuffix(24)', ordinalSuffix(24), 'th')

// ===== escapeHtml(& < > " ') =====
check('escapeHtml 基础', escapeHtml('<a & "b">'), '&lt;a &amp; &quot;b&quot;&gt;')
check('escapeHtml 单引号', escapeHtml("it's"), 'it&#39;s')

// ===== romanNumeral / letterIndex(Interfaces 契约) =====
check('romanNumeral(1)', romanNumeral(1), 'I')
check('romanNumeral(4)', romanNumeral(4), 'IV')
check('romanNumeral(9)', romanNumeral(9), 'IX')
check('romanNumeral(40)', romanNumeral(40), 'XL')
check('romanNumeral(2026)', romanNumeral(2026), 'MMXXVI')
check('letterIndex(1)', letterIndex(1), 'a')
check('letterIndex(26)', letterIndex(26), 'z')
check('letterIndex(27) 级联', letterIndex(27), 'aa')
check('letterIndex(52) 级联', letterIndex(52), 'az')

// ===== renderPointsLines 逐层运行计数 =====
const MULTI: OutlinePoint[] = [
  { level: 1, text: 'a' }, { level: 2, text: 'b' }, { level: 2, text: 'c' },
  { level: 3, text: 'd' }, { level: 4, text: 'e' }, { level: 4, text: 'f' },
  { level: 3, text: 'g' }, { level: 2, text: 'h' }, { level: 1, text: 'i' }, { level: 2, text: 'j' },
]
check(
  '多层编号序列(L1复位下层)',
  renderPointsLines(MULTI, false).map(l => l.split(' ')[0]),
  ['I.', '1.', '2.', '(1)', 'a.', 'b.', '(2)', '3.', 'II.', '1.'],
)
check(
  'html=true 编号与文本都转义',
  renderPointsLines([{ level: 4, text: '<b> & "x"' }], true),
  ['a. &lt;b&gt; &amp; &quot;x&quot;'],
)

// ===== renderOutlineGutenberg(完整 fixture, 与 skeleton 逐字对照) =====
const OUT = renderOutlineGutenberg(FIXTURE)
checkIncludes(
  'realtime iframe 行(skeleton 逐字)',
  OUT,
  '<iframe src="https://realtime.hainingchurch.cn/" style="width:100%; height:500px; border-radius: 8px; box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);"></iframe>',
)
checkIncludes(
  '信息行 Scripture/Hymns/Choir/Speaker/Title',
  OUT,
  '<p><strong>Scripture:</strong> Isaiah 40:3-5; Mark 1:1-4<br><strong>Hymns:</strong> 64, 100<br><strong>Choir:</strong> 75, 398<br><strong>Speaker:</strong> Li Gaosheng<br><strong>Title:</strong> Prepare the Way for the Lord</p>',
)
checkIncludes('编号段 I.', OUT, '<p>I. Confirm Justification</p>')
checkIncludes(
  'point 文本转义',
  OUT,
  '<p>2. A Witness of the Bright &lt;Lamp&gt; &amp; &quot;Light&quot;</p>',
)
checkIncludes('AI 问题标题段', OUT, '<p><em><strong>AI Generated Preparation Question: </strong></em></p>')
checkIncludes('AI 问题弯引号段(字面“ ”)', OUT, '<p>“Are the valleys of your emptiness being filled?”</p>')
checkIncludes('字面弯引号“', OUT, '“')
checkIncludes(
  'hymnal iframe 行(?no=64)',
  OUT,
  '<iframe src="https://www.hainingchurch.cn/public-access/hymnal/?no=64" style="width:100%; height:600px; border-radius: 8px; box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);"></iframe>',
)
checkIncludes(
  'Links 行1(skeleton 逐字)',
  OUT,
  '<li><em><a href="https://realtime.hainingchurch.cn/" target="about_blank">Live AI Translation (Beta)</a></em></li>',
)
checkIncludes(
  'Links 行2(skeleton 逐字)',
  OUT,
  '<li><a href="https://www.hainingchurch.cn/public-access/hymnal/" target="about_blank" data-type="page" data-id="3900"><em>Hymnal</em></a></li>',
)
checkIncludes('Links 标题段在 ul 之前', OUT, '<p><strong><em>Links</em></strong></p>\n<ul>')
check('结尾空段', OUT.endsWith('<!-- wp:paragraph -->\n<p></p>\n<!-- /wp:paragraph -->'), true)

// ===== questionEn 空/纯空白 → AI 问题两段整段跳过 =====
const NO_Q = renderOutlineGutenberg({ ...FIXTURE, questionEn: '' })
checkNotIncludes('questionEn 空 → 无 AI 问题段', NO_Q, 'AI Generated Preparation Question')
const BLANK_Q = renderOutlineGutenberg({ ...FIXTURE, questionEn: '   \n  ' })
checkNotIncludes('questionEn 纯空白 → 无 AI 问题段', BLANK_Q, 'AI Generated Preparation Question')

// ===== computeMissing(zh/en 任一侧缺失即缺失; 顺序=REQUIRED_FIELDS) =====
check('REQUIRED_FIELDS 顺序契约', [...REQUIRED_FIELDS], ['scripture', 'hymns', 'choir', 'speaker', 'title', 'points'])
check('computeMissing 完整→[]', computeMissing(FIXTURE), [])
check(
  'computeMissing zh.title 空→[title]',
  computeMissing({ ...FIXTURE, fields: { ...FIXTURE.fields, zh: { ...FIXTURE.fields.zh, title: '' } } }),
  ['title'],
)
check(
  'computeMissing en.hymns 空(zh 有)→[hymns]',
  computeMissing({ ...FIXTURE, fields: { ...FIXTURE.fields, en: { ...FIXTURE.fields.en, hymns: [] } } }),
  ['hymns'],
)
check(
  'computeMissing en.points 空→[points]',
  computeMissing({ ...FIXTURE, fields: { ...FIXTURE.fields, en: { ...FIXTURE.fields.en, points: [] } } }),
  ['points'],
)
check(
  'computeMissing 全空→全集(顺序)',
  computeMissing({ ...FIXTURE, fields: { zh: EMPTY_FIELDS, en: { ...EMPTY_FIELDS } } }),
  ['scripture', 'hymns', 'choir', 'speaker', 'title', 'points'],
)

// ===== nextSundayDate(上海口径; 今天=周日则今天) =====
check('nextSunday 周五→周日', nextSundayDate(Date.parse('2026-12-18T12:00:00+08:00')), '2026-12-20')
check('nextSunday 周日当天→当天', nextSundayDate(Date.parse('2026-12-20T12:00:00+08:00')), '2026-12-20')
check('nextSunday 周六→次日周日', nextSundayDate(Date.parse('2026-12-19T12:00:00+08:00')), '2026-12-20')
check('nextSunday 周一→下周日', nextSundayDate(Date.parse('2026-12-21T12:00:00+08:00')), '2026-12-27')

// ===== shanghaiDateKey(+8 偏移跨日) =====
check('shanghaiDateKey UTC17点=上海次日', shanghaiDateKey(Date.parse('2026-12-18T17:00:00Z')), '2026-12-19')

// ===== isValidOutlineDoc(读取形状校验: 结构不符一律 false → readOutlineDoc 按损坏 500) =====
check('isValid 合法 fixture→true', isValidOutlineDoc(FIXTURE), true)
check(
  'isValid 已同步文档(syncedAt/wpModified 为 string)→true',
  isValidOutlineDoc({ ...FIXTURE, syncedAt: '2026-12-18 21:30:00', wpModified: '2026-12-18T20:00:00' }),
  true,
)
check('isValid null→false', isValidOutlineDoc(null), false)
check('isValid 数组→false', isValidOutlineDoc([]), false)
check('isValid 字符串→false', isValidOutlineDoc('{"date":"2026-12-20"}'), false)
check('isValid date 格式错→false', isValidOutlineDoc({ ...FIXTURE, date: '2026-12-2' }), false)
check('isValid date 非法日历→false', isValidOutlineDoc({ ...FIXTURE, date: '2026-02-30' }), false)
check('isValid rawText 缺失→false', isValidOutlineDoc({ ...FIXTURE, rawText: undefined }), false)
check('isValid syncedAt 数字→false', isValidOutlineDoc({ ...FIXTURE, syncedAt: 123 }), false)
check(
  'isValid 缺 en.title 键→false',
  isValidOutlineDoc((() => {
    const d = structuredClone(FIXTURE)
    delete (d.fields.en as Record<string, unknown>).title
    return d
  })()),
  false,
)
check(
  'isValid 缺整个 fields.en 键→false',
  isValidOutlineDoc({ ...FIXTURE, fields: { zh: FIXTURE.fields.zh } as unknown as OutlineDoc['fields'] }),
  false,
)
check(
  'isValid points 非数组→false',
  isValidOutlineDoc({
    ...FIXTURE,
    fields: { ...FIXTURE.fields, en: { ...FIXTURE.fields.en, points: 'I. x' as unknown as OutlinePoint[] } },
  }),
  false,
)
check(
  'isValid points 项缺 text→false',
  isValidOutlineDoc({
    ...FIXTURE,
    fields: { ...FIXTURE.fields, en: { ...FIXTURE.fields.en, points: [{ level: 1 }] } },
  }),
  false,
)
check(
  'isValid points 项 level 非数字→false',
  isValidOutlineDoc({
    ...FIXTURE,
    fields: { ...FIXTURE.fields, en: { ...FIXTURE.fields.en, points: [{ level: '1', text: 'x' }] } },
  }),
  false,
)
check(
  'isValid hymns 项非 string→false',
  isValidOutlineDoc({
    ...FIXTURE,
    fields: { ...FIXTURE.fields, zh: { ...FIXTURE.fields.zh, hymns: [64] } },
  }),
  false,
)
// Task 2 extract 写出的完整文档必须能通过校验(回归护栏): JSON round-trip 后仍为 true
check(
  'isValid extract 形状 JSON round-trip→true',
  isValidOutlineDoc(JSON.parse(JSON.stringify(FIXTURE))),
  true,
)

// ===== pickHymnalNumber(众唱1→献唱1→献唱2→众唱2 顺序取第一个纯数字; 混合条目拆 、,，/ 取数字; 全无→1) =====
check('pick 全数字 → 众唱1', pickHymnalNumber({ hymns: ['64', '365'], choir: ['313', '398'] }), '64')
check(
  'pick 众唱1 曲名 → 献唱1',
  pickHymnalNumber({ hymns: ['Amazing Grace', '365'], choir: ['313', '398'] }),
  '313',
)
check(
  'pick 混合条目取内嵌数字',
  pickHymnalNumber({ hymns: ['奇异恩典、398'], choir: ['313'] }),
  '398',
)
check(
  'pick 献唱2 顺位',
  pickHymnalNumber({ hymns: ['奇异恩典'], choir: ['颂313', '398'] }),
  '398',
)
check(
  'pick 众唱2 顺位',
  pickHymnalNumber({ hymns: ['奇异恩典', '365'], choir: ['a', 'b'] }),
  '365',
)
check(
  'pick 全无数字 → 兜底 1',
  pickHymnalNumber({ hymns: ['奇异恩典'], choir: ['颂歌'] }),
  '1',
)
check('pick 空数组 → 兜底 1', pickHymnalNumber({ hymns: [], choir: [] }), '1')
check('pick "23A" 非纯数字段跳过', pickHymnalNumber({ hymns: ['23A'], choir: ['58'] }), '58')

// ===== renderOutlineGutenberg 手动覆盖 hymnalNo(仅纯数字生效, 否则回落自动选号) =====
check(
  'render 手动覆盖 → ?no=77',
  renderOutlineGutenberg(FIXTURE, { hymnalNo: '77' }).includes('hymnal/?no=77'),
  true,
)
check(
  'render 非数字覆盖被忽略 → 自动 ?no=64',
  renderOutlineGutenberg(FIXTURE, { hymnalNo: 'abc' }).includes('hymnal/?no=64'),
  true,
)
check(
  'render 不传 opts → 自动 ?no=64(回归)',
  renderOutlineGutenberg(FIXTURE).includes('hymnal/?no=64'),
  true,
)

// ===== 汇总 =====
if (failures > 0) {
  console.error(`${failures} 个断言失败`)
  process.exit(1)
}
console.log('ALL TESTS PASSED')
