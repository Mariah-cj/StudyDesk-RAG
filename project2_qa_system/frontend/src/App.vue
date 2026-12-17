<script setup>
import { ref, computed, onMounted } from 'vue'
import QaView from './views/QaView.vue'
import SearchView from './views/SearchView.vue'
import MistakeView from './views/MistakeView.vue'
import KbManageView from './views/KbManageView.vue'
import Icon from './components/Icon.vue'
import { api } from './api'

const tab = ref('qa')
const health = ref(null)
const kbs = ref([])
const activeKbId = ref('')

const TABS = [
  { id: 'qa',      label: '知识问答',   icon: 'chat' },
  { id: 'search',  label: '混合检索',   icon: 'search' },
  { id: 'mistake', label: '错题诊断',   icon: 'book' },
  { id: 'kb',      label: '资料库管理', icon: 'folder' },
]

const kbMissing = computed(() => health.value && health.value.vectorstore === 'missing')
const activeKb = computed(() => kbs.value.find(k => k.id === activeKbId.value) || null)

async function refreshKbs(preferId = null) {
  try {
    const res = await api.listKbs()
    kbs.value = res.items || []
    if (preferId && kbs.value.some(k => k.id === preferId)) {
      activeKbId.value = preferId
    } else if (!kbs.value.some(k => k.id === activeKbId.value)) {
      activeKbId.value = kbs.value.length ? kbs.value[0].id : ''
    }
  } catch {
    kbs.value = []
  }
}

onMounted(async () => {
  try {
    health.value = await api.health()
  } catch {
    health.value = { status: 'down', vectorstore: 'unknown' }
  }
  await refreshKbs()
})
</script>

<template>
  <div class="app">
    <header class="top">
      <div class="brand-mark">
        <Icon name="spark" :size="22" style="color:#fff" />
      </div>
      <div class="brand-text">
        <h1>StudyDesk RAG</h1>
        <div class="sub">本地私有化个人知识库与复习工作台</div>
      </div>

      <div class="kb-switcher" v-if="kbs.length">
        <Icon name="folder" :size="14" style="color:var(--primary);flex-shrink:0" />
        <select v-model="activeKbId" aria-label="选择当前知识库" class="kb-select">
          <option v-for="k in kbs" :key="k.id" :value="k.id">
            {{ k.name }}（{{ k.chunk_count }} 块）
          </option>
        </select>
        <button class="ghost" style="padding:5px 8px" title="新建或管理知识库" @click="tab = 'kb'">
          <Icon name="plus" :size="14" />
        </button>
      </div>

      <span
        v-if="health"
        class="health-badge"
        :class="{ warn: health.status !== 'ok' || kbMissing }"
        :title="health.model ? '模型：' + health.model : ''"
      >
        <span class="health-dot"></span>
        <template v-if="health.status !== 'ok'">服务离线</template>
        <template v-else-if="kbMissing">知识库未加载</template>
        <template v-else>本地就绪</template>
      </span>
    </header>

    <nav class="tabs">
      <button
        v-for="t in TABS" :key="t.id"
        :class="{ active: tab === t.id }"
        :aria-current="tab === t.id ? 'page' : undefined"
        @click="tab = t.id"
      >
        <Icon :name="t.icon" :size="15" />
        <span>{{ t.label }}</span>
      </button>
    </nav>

    <QaView v-if="tab === 'qa'" :kb-id="activeKbId" :kb-name="activeKb?.name || ''" />
    <SearchView v-else-if="tab === 'search'" :kb-id="activeKbId" :kb-name="activeKb?.name || ''" />
    <MistakeView v-else-if="tab === 'mistake'" :kb-id="activeKbId" :kb-name="activeKb?.name || ''" />
    <KbManageView
      v-else
      :kbs="kbs"
      :active-kb-id="activeKbId"
      @select="(id) => { activeKbId = id }"
      @updated="refreshKbs"
    />
  </div>
</template>

<style scoped>
.kb-switcher {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-left: auto;
  margin-right: 10px;
  background: var(--bg-elevated);
  border: 1px solid var(--border-strong);
  border-radius: 10px;
  padding: 4px 8px;
}
.kb-select {
  border: none;
  background: transparent;
  font-size: 13px;
  font-weight: 500;
  color: var(--text-primary);
  outline: none;
  max-width: 220px;
  cursor: pointer;
}
</style>
