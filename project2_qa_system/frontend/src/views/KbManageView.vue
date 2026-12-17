<script setup>
import { ref, watch, onMounted } from 'vue'
import { api } from '../api'
import Icon from '../components/Icon.vue'

const props = defineProps({
  kbs: { type: Array, default: () => [] },
  activeKbId: { type: String, default: '' },
})
const emit = defineEmits(['select', 'updated'])

const newName = ref('')
const newDesc = ref('')
const creating = ref(false)

const docs = ref([])
const loadingDocs = ref(false)
const docType = ref('note')
const chunkSize = ref(250)
const uploading = ref(false)
const dragOver = ref(false)
const statusMsg = ref('')
const error = ref('')

const TYPE_LABEL = { note: '笔记/教材', exercise: '习题/错题', doc: '参考资料' }

async function loadDocs() {
  if (!props.activeKbId) {
    docs.value = []
    return
  }
  loadingDocs.value = true
  try {
    const res = await api.listDocs(props.activeKbId)
    docs.value = res.items || []
  } catch (e) {
    error.value = e.message || '加载文档列表失败'
  } finally {
    loadingDocs.value = false
  }
}

watch(() => props.activeKbId, loadDocs)
onMounted(loadDocs)

async function createNewKb() {
  const name = newName.value.trim()
  if (!name || creating.value) return
  creating.value = true
  error.value = ''
  statusMsg.value = ''
  try {
    const kb = await api.createKb({ name, description: newDesc.value.trim() })
    newName.value = ''
    newDesc.value = ''
    statusMsg.value = `已创建知识库「${kb.name}」`
    emit('updated', kb.id)
  } catch (e) {
    error.value = e.message || '创建失败'
  } finally {
    creating.value = false
  }
}

async function removeKb(kb) {
  if (!confirm(`确定删除知识库「${kb.name}」及其全部向量索引吗？`)) return
  error.value = ''
  statusMsg.value = ''
  try {
    await api.deleteKb(kb.id)
    statusMsg.value = `已删除知识库「${kb.name}」`
    emit('updated')
  } catch (e) {
    error.value = e.message || '删除失败'
  }
}

function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const str = String(reader.result || '')
      const idx = str.indexOf(',')
      resolve(idx >= 0 ? str.slice(idx + 1) : str)
    }
    reader.onerror = () => reject(new Error('读取文件失败'))
    reader.readAsDataURL(file)
  })
}

async function handleFiles(fileList) {
  if (!props.activeKbId || !fileList || !fileList.length || uploading.value) return
  uploading.value = true
  error.value = ''
  statusMsg.value = ''
  let okCount = 0
  let totalChunks = 0
  try {
    for (const file of Array.from(fileList)) {
      const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase()
      const payload = {
        filename: file.name,
        doc_type: docType.value,
        chunk_size: Number(chunkSize.value) || 250,
      }
      if (ext === '.pdf') {
        payload.content_base64 = await readFileAsBase64(file)
      } else {
        payload.content_text = await file.text()
      }
      const res = await api.uploadDoc(props.activeKbId, payload)
      okCount += 1
      totalChunks += res.chunk_count || 0
    }
    statusMsg.value = `成功导入 ${okCount} 个文件，新增 ${totalChunks} 个知识切片`
    emit('updated', props.activeKbId)
    await loadDocs()
  } catch (e) {
    error.value = e.message || '导入失败'
  } finally {
    uploading.value = false
  }
}

function onDrop(e) {
  dragOver.value = false
  handleFiles(e.dataTransfer?.files)
}

async function removeDoc(doc) {
  error.value = ''
  statusMsg.value = ''
  try {
    await api.deleteDoc(props.activeKbId, doc.doc_id)
    statusMsg.value = `已移除文档「${doc.filename}」`
    emit('updated', props.activeKbId)
    await loadDocs()
  } catch (e) {
    error.value = e.message || '删除文档失败'
  }
}
</script>

<template>
  <section class="panel">
    <div v-if="error" class="err" role="alert" style="margin-bottom:16px">
      <strong>操作失败：</strong>{{ error }}
    </div>
    <div v-if="statusMsg" class="ok-banner" style="margin-bottom:16px">
      <Icon name="check" :size="14" /> {{ statusMsg }}
    </div>

    <!-- 新建知识库 -->
    <div class="kb-section">
      <label class="field">新建学科 / 主题知识库</label>
      <div class="row" style="gap:10px;align-items:stretch">
        <input
          type="text"
          v-model="newName"
          placeholder="知识库名称（例如：操作系统笔记、算法面试、深度学习）"
          style="flex:1.2"
          @keydown.enter="createNewKb"
        />
        <input
          type="text"
          v-model="newDesc"
          placeholder="简短说明（可选）"
          style="flex:1"
          @keydown.enter="createNewKb"
        />
        <button class="primary" :disabled="creating || !newName.trim()" @click="createNewKb">
          <Icon name="plus" :size="15" />
          {{ creating ? '创建中' : '新建' }}
        </button>
      </div>
    </div>

    <!-- 已有知识库列表 -->
    <div class="kb-section" style="margin-top:20px">
      <label class="field">我的知识库 · {{ kbs.length }}</label>
      <div class="kb-grid">
        <div
          v-for="kb in kbs"
          :key="kb.id"
          class="kb-card"
          :class="{ active: kb.id === activeKbId }"
          @click="emit('select', kb.id)"
        >
          <div class="kb-card-head">
            <span class="kb-card-title">
              <Icon name="folder" :size="15" style="color:var(--primary)" />
              {{ kb.name }}
            </span>
            <button
              class="ghost icon-del"
              title="删除该知识库"
              @click.stop="removeKb(kb)"
            >
              <Icon name="trash" :size="14" />
            </button>
          </div>
          <p class="kb-card-desc">{{ kb.description || '本地私有化知识库' }}</p>
          <div class="kb-card-meta">
            <span>{{ kb.doc_count }} 份文档</span>
            <span>·</span>
            <span>{{ kb.chunk_count }} 个切片</span>
          </div>
        </div>
      </div>
    </div>

    <!-- 上传资料到当前知识库 -->
    <div v-if="activeKbId" class="kb-section" style="margin-top:22px">
      <label class="field">导入学习资料（支持 Markdown / TXT / PDF / JSONL）</label>
      <div class="row" style="margin-bottom:10px;gap:12px">
        <div style="width:150px">
          <label class="field" style="font-weight:500">资料分类</label>
          <select v-model="docType">
            <option value="note">笔记 / 教材</option>
            <option value="exercise">习题 / 错题</option>
            <option value="doc">参考资料</option>
          </select>
        </div>
        <div style="width:110px">
          <label class="field" style="font-weight:500">切片字数</label>
          <input type="text" v-model.number="chunkSize" />
        </div>
      </div>

      <label
        class="dropzone"
        :class="{ over: dragOver, busy: uploading }"
        @dragover.prevent="dragOver = true"
        @dragleave.prevent="dragOver = false"
        @drop.prevent="onDrop"
      >
        <input
          type="file"
          multiple
          accept=".md,.markdown,.txt,.pdf,.jsonl"
          style="display:none"
          :disabled="uploading"
          @change="(e) => { handleFiles(e.target.files); e.target.value = '' }"
        />
        <Icon name="upload" :size="22" style="color:var(--primary)" />
        <div style="font-weight:600;margin-top:6px">
          {{ uploading ? '正在解析、切片并写入本地向量库…' : '拖拽文件到此处，或点击选择本地文件' }}
        </div>
        <div style="font-size:12px;color:var(--text-muted);margin-top:2px">
          Markdown 自动按标题层级切分；PDF 按页提取；全程本地离线处理
        </div>
      </label>

      <!-- 文档清单 -->
      <div class="sources" style="margin-top:18px">
        <h4>当前知识库文档 · {{ docs.length }}</h4>
        <div v-if="loadingDocs" class="skeleton" style="width:60%"></div>
        <div v-else-if="!docs.length" class="empty" style="padding:20px">
          当前知识库暂无文档，请从上方导入 Markdown / TXT / PDF 文件
        </div>
        <article v-for="d in docs" :key="d.doc_id" class="source-item">
          <div class="t">
            <span>{{ d.filename }}</span>
            <div style="display:flex;align-items:center;gap:8px">
              <span class="score">{{ d.chunk_count }} 块</span>
              <button class="ghost icon-del" title="删除文档" @click="removeDoc(d)">
                <Icon name="trash" :size="14" />
              </button>
            </div>
          </div>
          <p class="s">
            {{ TYPE_LABEL[d.doc_type] || d.doc_type }} · 导入于 {{ d.uploaded_at }}
          </p>
        </article>
      </div>
    </div>
  </section>
</template>

<style scoped>
.ok-banner {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 14px;
  border-radius: 10px;
  background: var(--success-soft);
  color: var(--success);
  font-size: 13px;
  font-weight: 500;
}
.kb-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
  gap: 12px;
}
.kb-card {
  background: var(--bg-elevated);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  padding: 12px 14px;
  cursor: pointer;
  transition: all 0.15s var(--ease);
}
.kb-card:hover {
  border-color: var(--primary);
}
.kb-card.active {
  border-color: var(--primary);
  background: var(--primary-soft);
}
.kb-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.kb-card-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  font-size: 14px;
}
.kb-card-desc {
  font-size: 12px;
  color: var(--text-secondary);
  margin: 6px 0 8px;
  line-height: 1.45;
}
.kb-card-meta {
  display: flex;
  gap: 6px;
  font-size: 12px;
  color: var(--text-muted);
}
.icon-del {
  padding: 4px 6px;
  color: var(--text-muted);
}
.icon-del:hover {
  color: var(--danger);
}
.dropzone {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 26px 16px;
  border: 1.5px dashed var(--border-strong);
  border-radius: 12px;
  background: var(--bg-base);
  cursor: pointer;
  text-align: center;
  transition: all 0.15s var(--ease);
}
.dropzone:hover,
.dropzone.over {
  border-color: var(--primary);
  background: var(--primary-soft);
}
.dropzone.busy {
  opacity: 0.7;
  cursor: wait;
}
</style>
