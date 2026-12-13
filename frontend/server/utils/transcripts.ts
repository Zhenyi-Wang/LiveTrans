// 主日字幕存档的路径工具: 列表/详情接口与 monitor.ts 的存档目录口径一致
// 存档结构: <root>/<YYYY>/<MM>/<YYYY-MM-DD>.json
import { join, resolve } from 'node:path'

// 存档根目录: 默认相对进程工作目录(容器 /app/transcripts, 本地 dev frontend/transcripts),
// NUXT_TRANSCRIPT_DIR 可运行时覆盖(与 monitor 存档共用同一个 runtimeConfig)
export function transcriptRoot(): string {
  return resolve(process.cwd(), String(useRuntimeConfig().transcriptDir || 'transcripts'))
}

// 严格日历校验: 先过正则, 再用 Date.UTC 回写年月日必须一致
// (拒绝 2026-13-99、2026-02-30、2026-2-03 这类非法/不规整日期)
export function isRealCalendarDate(date: string): boolean {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date)
  if (!m) return false
  const year = Number(m[1])
  const month = Number(m[2])
  const day = Number(m[3])
  const d = new Date(Date.UTC(year, month - 1, day))
  return d.getUTCFullYear() === year && d.getUTCMonth() === month - 1 && d.getUTCDate() === day
}

// 由已校验的日期重组成存档文件路径; 不接受任意路径输入(防穿越)
export function transcriptFilePath(date: string): string {
  if (!isRealCalendarDate(date)) {
    // 防御性兜底: 调用方必须先校验; 宁可抛错也不拼出越界路径
    throw new Error(`invalid transcript date: ${date}`)
  }
  return join(transcriptRoot(), date.slice(0, 4), date.slice(5, 7), `${date}.json`)
}