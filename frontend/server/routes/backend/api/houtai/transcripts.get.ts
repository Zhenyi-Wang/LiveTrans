// 后台存档列表: 严格扫描 <root>/<YYYY>/<MM>/<YYYY-MM-DD>.json, 按日期倒序返回
// 目录不存在 → 空列表; 其他读取错误 → 500 统一 JSON; 所有响应 no-store
import { readdir, stat } from 'node:fs/promises'
import { join } from 'node:path'
import type { Dirent, Stats } from 'node:fs'
import { adminGuard } from '~/server/utils/adminAuth'
import { transcriptRoot } from '~/server/utils/transcripts'

const YEAR_RE = /^\d{4}$/
const MONTH_RE = /^\d{2}$/
const FILE_RE = /^(\d{4})-(\d{2})-(\d{2})\.json$/

interface TranscriptItem {
  date: string
  size: number
  modifiedAt: number
}

export default defineEventHandler(async (event) => {
  setResponseHeader(event, 'Cache-Control', 'no-store')
  try {
    const denied = adminGuard(event)
    if (denied) return denied

    const root = transcriptRoot()
    const items: TranscriptItem[] = []

    let yearEntries: Dirent[]
    try {
      yearEntries = await readdir(root, { withFileTypes: true })
    } catch (e: any) {
      if (e?.code === 'ENOENT') return { ok: true, items } // 还没有任何存档
      throw e
    }

    for (const yearEntry of yearEntries) {
      if (!yearEntry.isDirectory() || !YEAR_RE.test(yearEntry.name)) continue
      const year = yearEntry.name
      let monthEntries: Dirent[]
      try {
        monthEntries = await readdir(join(root, year), { withFileTypes: true })
      } catch (e: any) {
        if (e?.code === 'ENOENT') continue // 扫描期间被删除/移动
        throw e
      }
      for (const monthEntry of monthEntries) {
        if (!monthEntry.isDirectory() || !MONTH_RE.test(monthEntry.name)) continue
        const month = monthEntry.name
        let fileEntries: Dirent[]
        try {
          fileEntries = await readdir(join(root, year, month), { withFileTypes: true })
        } catch (e: any) {
          if (e?.code === 'ENOENT') continue
          throw e
        }
        for (const fileEntry of fileEntries) {
          if (!fileEntry.isFile()) continue
          const m = FILE_RE.exec(fileEntry.name)
          if (!m) continue
          // 文件名中的年月必须与所在目录一致, 错放的文件不入列表
          if (m[1] !== year || m[2] !== month) continue
          let st: Stats
          try {
            st = await stat(join(root, year, month, fileEntry.name))
          } catch (e: any) {
            if (e?.code === 'ENOENT') continue // 列出后、stat 前被删除
            throw e
          }
          items.push({
            date: `${m[1]}-${m[2]}-${m[3]}`,
            size: st.size,
            modifiedAt: Math.round(st.mtimeMs), // epoch ms 取整(stat 的 mtimeMs 带亚毫秒小数)
          })
        }
      }
    }

    items.sort((a, b) => b.date.localeCompare(a.date))
    return { ok: true, items }
  } catch (e: any) {
    console.error(`[houtai] transcripts list failed: ${e?.message || e}`)
    setResponseStatus(event, 500)
    return { ok: false, error: 'internal_error' }
  }
})