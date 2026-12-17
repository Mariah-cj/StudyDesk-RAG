<script setup>
import { ref, computed, onUnmounted } from 'vue'
import { api } from '../api'
import Icon from '../components/Icon.vue'
import MarkdownText from '../components/MarkdownText.vue'

const props = defineProps({
  kbId: { type: String, default: '' },
  kbName: { type: String, default: '' },
})

const question = ref('')
const loading = ref(false)
const streaming = ref(false)
const result = ref(null)
const error = ref('')

const elapsed = ref(0)
let timer = null
function startClock() {
  elapsed.value = 0
  timer = setInterval(() => { elapsed.value += 1 }, 1000)
}
function stopClock() {
  if (timer) { clearInterval(timer); timer = null }
}
onUnmounted(stopClock)

const phaseText = computed(() => {
  if (streaming.value) return '正在流式生成回答…'
  const s = elapsed.value
  if (s < 5) return '正在混合检索知识库…'
  if (s < 25) return '模型正在阅读命中资料…'
  return '仍在推理，请稍候…'
})

const samples = [
  '为什么混合检索需要加权 RRF 而不是等权？',
  '本地部署时为什么关闭 cuDNN SDPA？',
  '单阈值拒答为什么会存在正负例重叠？',
]

async function ask() {
  const q = question.value.trim()
  if (!q || loading.value) return
  loading.value = true
  streaming.value = false
  error.value = ''
  result.value = { answer: '', sources: [], insufficient: false, latency_ms: undefined }
  startClock()
  try {
    await api.qaStream(q, props.kbId || null, {
      onMeta(meta) {
        result.value.sources = meta.sources || []
        result.value.insufficient = Boolean(meta.insufficient)
      },
      onDelta(piece) {
        streaming.value = true
        result.value.answer += piece
      },
      onDone(done) {
        if (done.answer && !result.value.answer) result.value.answer = done.answer
        result.value.insufficient = Boolean(done.insufficient)
        result.value.latency_ms = done.latency_ms
      },
    })
  } catch (e) {
    error.value = e.message || '请求失败'
    if (!result.value.answer) result.value = null
  } finally {
    loading.value = false
    streaming.value = false
    stopClock()
  }
}

function useSample(s) {
  question.value = s
  ask()
}
</script>

<template>
  <section class="panel">
    <label class="field">
      向知识库提问
      <span v-if="kbName" style="font-weight:400;color:var(--text-muted)"> · {{ kbName }}</span>
    </label>
    <textarea
      v-model="question"
      rows="3"
      placeholder="输入你想复习或查询的问题，系统将结合当前知识库作答并标注出处…"
      @keydown.ctrl.enter="ask"
    />

    <div class="row">
      <div class="grow" style="font-size:12px;color:var(--text-muted)">
        Ctrl + Enter 快速提交 · 支持 SSE 实时流式输出与 KaTeX 公式
      </div>
      <button class="primary" :disabled="loading || !question.trim()" @click="ask">
        <Icon name="send" :size="15" />
        {{ loading ? (streaming ? '生成中' : '检索中') : '提问' }}
      </button>
    </div>

    <div class="row" style="gap:8px;margin-top:2px">
      <span style="font-size:12px;color:var(--text-muted);margin-right:2px">示例：</span>
      <button v-for="(s, i) in samples" :key="i" class="ghost" @click="useSample(s)">
        {{ s.length > 18 ? s.slice(0, 18) + '…' : s }}
      </button>
    </div>

    <div v-if="error" class="err" role="alert">
      <strong>请求失败：</strong>{{ error }}
    </div>

    <div v-if="loading && !streaming" style="margin-top:22px">
      <div class="progress-bar"><span :style="{ width: Math.min(92, elapsed * 4) + '%' }"></span></div>
      <p class="progress-text">
        {{ phaseText }}
        <span class="num" style="margin-left:8px">{{ elapsed }}s</span>
      </p>
      <div class="skeleton" style="width:38%"></div>
      <div class="skeleton"></div>
      <div class="skeleton" style="width:72%"></div>
    </div>

    <template v-if="result && (streaming || !loading)">
      <div style="margin-top:22px;display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <span class="result-badge" :class="result.insufficient ? 'warn' : 'ok'">
          <Icon :name="result.insufficient ? 'alert' : 'check'" :size="13" />
          {{ result.insufficient ? '资料未覆盖 · 已声明缺口' : (streaming ? '流式生成中…' : '基于知识库作答') }}
        </span>
        <span class="meta" v-if="result.latency_ms !== undefined" style="margin:0">
          耗时 <span class="num">{{ result.latency_ms }}</span> ms
        </span>
      </div>

      <div class="answer"><MarkdownText :text="result.answer" /></div>

      <div class="sources" v-if="result.sources && result.sources.length">
        <h4>引用来源 · {{ result.sources.length }}</h4>
        <article v-for="(s, i) in result.sources" :key="i" class="source-item">
          <div class="t">
            <span>{{ s.title }}</span>
            <span class="score">{{ Number(s.score).toFixed(3) }}</span>
          </div>
          <p class="snip">{{ s.snippet }}</p>
        </article>
      </div>
      <p v-else-if="!loading" class="meta">未返回来源</p>
    </template>

    <div v-if="!result && !loading && !error" class="empty">
      <div class="empty-icon"><Icon name="inbox" :size="22" /></div>
      输入问题后点击「提问」，将实时流式输出回答并展示命中的知识库出处
    </div>
  </section>
</template>
