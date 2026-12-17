<script setup>
import { ref, computed, onUnmounted } from 'vue'
import { api } from '../api'
import Icon from '../components/Icon.vue'
import MarkdownText from '../components/MarkdownText.vue'

const props = defineProps({
  kbId: { type: String, default: '' },
  kbName: { type: String, default: '' },
})

const wrong = ref('')
const userAnswer = ref('')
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
  if (streaming.value) return '正在流式生成错因点评…'
  const s = elapsed.value
  if (s < 8) return '正在检索相关参考资料与相似习题…'
  return '正在对照知识库分析作答…'
})

async function analyze() {
  const w = wrong.value.trim()
  if (!w || loading.value) return
  loading.value = true
  streaming.value = false
  error.value = ''
  result.value = { analysis: '', similar: [], latency_ms: undefined }
  startClock()
  try {
    await api.mistakeStream(w, userAnswer.value.trim(), props.kbId || null, {
      onMeta(meta) {
        result.value.similar = meta.similar || []
      },
      onDelta(piece) {
        streaming.value = true
        result.value.analysis += piece
      },
      onDone(done) {
        if (done.analysis && !result.value.analysis) result.value.analysis = done.analysis
        result.value.latency_ms = done.latency_ms
      },
    })
  } catch (e) {
    error.value = e.message || '请求失败'
    if (!result.value.analysis) result.value = null
  } finally {
    loading.value = false
    streaming.value = false
    stopClock()
  }
}
</script>

<template>
  <section class="panel">
    <label class="field">
      错题 / 疑难概念
      <span v-if="kbName" style="font-weight:400;color:var(--text-muted)"> · {{ kbName }}</span>
    </label>
    <textarea
      v-model="wrong"
      rows="3"
      placeholder="粘贴做错的题目或让你困惑的知识点…"
    />

    <label class="field" style="margin-top:16px">
      你的作答 / 理解<span style="font-weight:400;color:var(--text-muted)">（可选）</span>
    </label>
    <textarea
      v-model="userAnswer"
      rows="2"
      placeholder="写下你的原始思路或错误答案，便于定位偏差"
    />

    <div class="row">
      <div class="grow" style="font-size:12px;color:var(--text-muted)">
        提交后自动关联知识库参考片段并流式输出结构化错因点评
      </div>
      <button class="primary" :disabled="loading || !wrong.trim()" @click="analyze">
        <Icon name="book" :size="15" />
        {{ loading ? (streaming ? '点评中' : '检索中') : '分析错题' }}
      </button>
    </div>

    <div v-if="error" class="err" role="alert">
      <strong>请求失败：</strong>{{ error }}
    </div>

    <div v-if="loading && !streaming" style="margin-top:22px">
      <div class="progress-bar"><span :style="{ width: Math.min(92, elapsed * 3) + '%' }"></span></div>
      <p class="progress-text">
        {{ phaseText }}
        <span class="num" style="margin-left:8px">{{ elapsed }}s</span>
      </p>
      <div class="skeleton" style="width:34%"></div>
      <div class="skeleton"></div>
      <div class="skeleton" style="width:60%"></div>
    </div>

    <template v-if="result && (streaming || !loading)">
      <div style="margin-top:22px;display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <span class="result-badge ok">
          <Icon name="check" :size="13" />
          {{ streaming ? '流式点评中…' : '点评已生成' }}
        </span>
        <span class="meta" v-if="result.latency_ms !== undefined" style="margin:0">
          耗时 <span class="num">{{ result.latency_ms }}</span> ms
        </span>
      </div>

      <div class="answer"><MarkdownText :text="result.analysis" /></div>

      <div class="sources" v-if="result.similar && result.similar.length">
        <h4>相关参考与相似习题 · {{ result.similar.length }}</h4>
        <article v-for="(s, i) in result.similar" :key="i" class="source-item">
          <div class="t">
            <span>{{ s.title }}</span>
          </div>
          <p class="s">{{ s.source }}</p>
        </article>
      </div>
      <p v-else-if="!loading" class="meta">未检索到相关参考资料</p>
    </template>

    <div v-if="!result && !loading && !error" class="empty">
      <div class="empty-icon"><Icon name="book" :size="22" /></div>
      提交错题后，系统将关联当前知识库资料并指出错误所在与正确思路
    </div>
  </section>
</template>
