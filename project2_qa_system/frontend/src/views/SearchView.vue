<script setup>
import { ref } from 'vue'
import { api } from '../api'
import Icon from '../components/Icon.vue'

const props = defineProps({
  kbId: { type: String, default: '' },
  kbName: { type: String, default: '' },
})

const query = ref('')
const topk = ref(5)
const typeFilter = ref('')
const loading = ref(false)
const items = ref(null)
const error = ref('')

const TYPE_LABEL = {
  note: '笔记/教材',
  exercise: '习题/错题',
  doc: '参考资料',
  chapter: '笔记/讲义',
  exam: '习题',
}

function fmtScore(s) {
  if (s === null || s === undefined) return '-'
  return Number(s).toFixed(3)
}

async function run() {
  const q = query.value.trim()
  if (!q || loading.value) return
  loading.value = true
  error.value = ''
  items.value = null
  try {
    const res = await api.search(q, topk.value, props.kbId || null, typeFilter.value || null)
    items.value = res.items || []
  } catch (e) {
    error.value = e.message || '请求失败'
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <section class="panel">
    <label class="field">
      混合检索（BGE 向量 + BM25 词法）
      <span v-if="kbName" style="font-weight:400;color:var(--text-muted)"> · {{ kbName }}</span>
    </label>
    <textarea
      v-model="query"
      rows="2"
      placeholder="输入关键词、概念或自然语言描述，快速定位知识库原文片段…"
      @keydown.ctrl.enter="run"
    />

    <div class="row">
      <div style="width:92px">
        <label class="field" style="font-weight:500">返回条数</label>
        <input type="text" v-model.number="topk" />
      </div>
      <div style="width:160px">
        <label class="field" style="font-weight:500">资料类型</label>
        <select v-model="typeFilter">
          <option value="">全部类型</option>
          <option value="note">仅笔记/教材</option>
          <option value="exercise">仅习题/错题</option>
          <option value="doc">仅参考资料</option>
        </select>
      </div>
      <div class="grow"></div>
      <button class="primary" :disabled="loading || !query.trim()" @click="run">
        <Icon name="search" :size="15" />
        {{ loading ? '检索中' : '检索' }}
      </button>
    </div>

    <div v-if="error" class="err" role="alert">
      <strong>请求失败：</strong>{{ error }}
    </div>

    <div v-if="loading" style="margin-top:22px">
      <div v-for="i in 3" :key="i" class="source-item" style="pointer-events:none">
        <div class="skeleton" style="width:46%"></div>
        <div class="skeleton"></div>
        <div class="skeleton" style="width:68%"></div>
      </div>
    </div>

    <template v-if="items && !loading">
      <p class="meta" style="margin-top:20px">
        命中 <span class="num">{{ items.length }}</span> 条
      </p>
      <div v-if="!items.length" class="empty">
        <div class="empty-icon"><Icon name="search" :size="22" /></div>
        没有检索到相关内容，可尝试更换关键词或放宽类型过滤
      </div>
      <div v-else class="sources">
        <article v-for="(it, i) in items" :key="i" class="source-item">
          <div class="t">
            <span>{{ it.title }}</span>
            <span class="score" title="余弦相似度">{{ fmtScore(it.score) }}</span>
          </div>
          <p class="s">
            {{ it.source }}<span v-if="it.type"> · {{ TYPE_LABEL[it.type] || it.type }}</span>
          </p>
          <p class="snip">{{ it.content }}</p>
        </article>
      </div>
    </template>

    <div v-if="!items && !loading && !error" class="empty">
      <div class="empty-icon"><Icon name="doc" :size="22" /></div>
      输入关键词后检索，结果按相似度排序并标注文档出处
    </div>
  </section>
</template>
