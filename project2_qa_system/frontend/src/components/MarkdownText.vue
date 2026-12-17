<script setup>
// 轻量排版渲染：处理模型输出里的 LaTeX 公式与常见 Markdown 标记。
// 为什么要它：实测模型会输出 \[ \mathcal{F}\{f(x-t)\} = ... \]，
// 当纯文本渲染是明显的视觉破绽。
import { computed } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'

const props = defineProps({ text: { type: String, default: '' } })

function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

function tex(expr, display) {
  try {
    return katex.renderToString(expr, { displayMode: display, throwOnError: false, strict: false, output: 'html' })
  } catch { return esc(expr) }
}

const html = computed(() => {
  let s = props.text || ''
  const store = []
  // 唯一 token，避免与正文冲突
  const put = (h) => { store.push(h); return '\u2063PH' + (store.length - 1) + '\u2063' }

  // 块级公式优先（要求独占一行）
  s = s.replace(/\\\[([\s\S]+?)\\\]/g, (_, m) => put(tex(m.trim(), true)))
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => put(tex(m.trim(), true)))
  // 行内公式
  s = s.replace(/\\\(([\s\S]+?)\\\)/g, (_, m) => put(tex(m.trim(), false)))
  s = s.replace(/\$([^$\n]+?)\$/g, (_, m) => put(tex(m.trim(), false)))

  // 转义正文
  s = esc(s)

  // Markdown 轻量规则
  s = s.replace(/^#{1,6}\s+(.+)$/gm, '<div class="md-h">$1</div>')
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
  // 列表：连续的行合并成 ul
  s = s.replace(/(?:^|\n)((?:\s*[-*]\s+.+(?:\n|$))+)/g, (m) => {
    const items = m.trim().split('\n').map(l => l.replace(/^\s*[-*]\s+/, '')).filter(Boolean)
    return '\n<ul>' + items.map(i => '<li>' + i + '</li>').join('') + '</ul>\n'
  })
  s = s.replace(/\n{2,}/g, '</p><p>')
  s = s.replace(/\n/g, '<br>')

  s = '<p>' + s + '</p>'
  // 还原公式
  s = s.replace(/\u2063PH(\d+)\u2063/g, (_, i) => store[Number(i)] || '')

  // 清理未闭合的定界符：模型输出被 max_tokens 截断时，会出现只有 \[ 没有 \] 的情况，
  // 此时上面的公式正则匹配不到，会原样露出反斜杠方括号，非常难看。
  s = s.replace(/\\\[[\s\S]*$/, (m) => '<div class="md-tex-fallback">' + m.replace(/^\\\[/, '') + '</div>')
  s = s.replace(/\\\[/g, '').replace(/\\\]/g, '')
  s = s.replace(/\\\(/g, '').replace(/\\\)/g, '')
  return s
})
</script>

<template>
  <div class="md-body" v-html="html" />
</template>

<style scoped>
.md-body :deep(p) { margin: 0 0 10px; }
.md-body :deep(p:last-child) { margin-bottom: 0; }
.md-body :deep(.md-h) {
  font-family: var(--font-head); font-weight: 600; font-size: 14px;
  margin: 16px 0 9px; color: var(--text-primary); letter-spacing: -0.005em;
}
.md-body :deep(ul) { margin: 8px 0 12px; padding-left: 20px; }
.md-body :deep(li) { margin-bottom: 5px; }
.md-body :deep(strong) { font-weight: 600; color: #0B1220; }
.md-body :deep(.katex-display) { margin: 14px 0; overflow-x: auto; overflow-y: hidden; padding: 2px 0; }
.md-body :deep(.md-tex-fallback) {
  font-family: var(--font-mono);
  font-size: 12.5px;
  line-height: 1.7;
  color: var(--text-secondary);
  background: rgba(15, 23, 42, 0.035);
  border-left: 2px solid var(--border-strong);
  border-radius: 0 6px 6px 0;
  padding: 8px 12px;
  margin: 10px 0;
  white-space: pre-wrap;
  word-break: break-word;
}
.md-body :deep(.katex) { font-size: 1.03em; }
</style>