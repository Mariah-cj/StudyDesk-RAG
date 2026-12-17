// StudyDesk RAG 统一 API 层（支持多知识库管理 + SSE 流式问答/错题分析）

const BASE = '/api'

export const TIMEOUT = {
  fast: 30_000,
  upload: 120_000,
  llm: 600_000,
}

class ApiError extends Error {
  constructor(code, message, status) {
    super(message || code || '请求失败')
    this.name = 'ApiError'
    this.code = code
    this.status = status
  }
}

async function request(path, { method = 'GET', body, timeoutMs = TIMEOUT.fast } = {}) {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  let res
  try {
    res = await fetch(BASE + path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
    })
  } catch (e) {
    if (e.name === 'AbortError') {
      throw new ApiError('TIMEOUT', `请求超时（${Math.round(timeoutMs / 1000)}s），请重试。`)
    }
    throw new ApiError('NETWORK', '无法连接后端服务，请确认 8123 端口已启动。')
  } finally {
    clearTimeout(timer)
  }

  let data = null
  try {
    data = await res.json()
  } catch {
    throw new ApiError('BAD_RESPONSE', `服务返回非 JSON（HTTP ${res.status}）`, res.status)
  }

  if (data && data.error) {
    throw new ApiError(data.error.code, data.error.message, res.status)
  }
  if (!res.ok) {
    throw new ApiError('HTTP_' + res.status, `服务错误 HTTP ${res.status}`, res.status)
  }
  return data
}

async function streamPost(path, body, { onMeta, onDelta, onDone } = {}) {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT.llm)
  let res
  try {
    res = await fetch(BASE + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    })
  } catch (e) {
    clearTimeout(timer)
    if (e.name === 'AbortError') {
      throw new ApiError('TIMEOUT', '流式请求超时，请重试。')
    }
    throw new ApiError('NETWORK', '无法连接后端服务，请确认 8123 端口已启动。')
  }

  const ctype = res.headers.get('content-type') || ''
  if (!ctype.includes('text/event-stream')) {
    clearTimeout(timer)
    const data = await res.json().catch(() => null)
    if (data && data.error) throw new ApiError(data.error.code, data.error.message, res.status)
    throw new ApiError('BAD_RESPONSE', `非预期响应类型：${ctype || res.status}`, res.status)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  let finalData = null

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop() || ''
      for (const blk of blocks) {
        let ev = 'message'
        let dataStr = ''
        for (const line of blk.split('\n')) {
          if (line.startsWith('event:')) ev = line.slice(6).trim()
          else if (line.startsWith('data:')) dataStr += line.slice(5).trim()
        }
        if (!dataStr) continue
        let obj = null
        try {
          obj = JSON.parse(dataStr)
        } catch {
          continue
        }
        if (ev === 'meta' && onMeta) onMeta(obj)
        else if (ev === 'delta' && onDelta) onDelta(obj.text || '')
        else if (ev === 'done') {
          finalData = obj
          if (onDone) onDone(obj)
        }
      }
    }
  } finally {
    clearTimeout(timer)
  }
  return finalData
}

export const api = {
  health: () => request('/health', { timeoutMs: TIMEOUT.fast }),

  search: (query, top_k = 5, kb_id = null, type = null) =>
    request('/search', {
      method: 'POST',
      body: { query, top_k, ...(kb_id ? { kb_id } : {}), ...(type ? { type } : {}) },
      timeoutMs: TIMEOUT.fast,
    }),

  qa: (question, kb_id = null) =>
    request('/qa', {
      method: 'POST',
      body: { question, ...(kb_id ? { kb_id } : {}) },
      timeoutMs: TIMEOUT.llm,
    }),

  qaStream: (question, kb_id = null, handlers = {}) =>
    streamPost('/qa/stream', { question, ...(kb_id ? { kb_id } : {}) }, handlers),

  mistake: (wrong_answer, user_answer, kb_id = null) =>
    request('/mistake', {
      method: 'POST',
      body: { wrong_answer, user_answer, ...(kb_id ? { kb_id } : {}) },
      timeoutMs: TIMEOUT.llm,
    }),

  mistakeStream: (wrong_answer, user_answer, kb_id = null, handlers = {}) =>
    streamPost(
      '/mistake/stream',
      { wrong_answer, user_answer, ...(kb_id ? { kb_id } : {}) },
      handlers
    ),

  // 多知识库管理
  listKbs: () => request('/kbs', { timeoutMs: TIMEOUT.fast }),
  createKb: (payload) => request('/kbs', { method: 'POST', body: payload, timeoutMs: TIMEOUT.fast }),
  deleteKb: (kbId) => request(`/kbs/${encodeURIComponent(kbId)}`, { method: 'DELETE', timeoutMs: TIMEOUT.fast }),
  listDocs: (kbId) => request(`/kbs/${encodeURIComponent(kbId)}/docs`, { timeoutMs: TIMEOUT.fast }),
  uploadDoc: (kbId, payload) =>
    request(`/kbs/${encodeURIComponent(kbId)}/upload`, {
      method: 'POST',
      body: payload,
      timeoutMs: TIMEOUT.upload,
    }),
  deleteDoc: (kbId, docId) =>
    request(`/kbs/${encodeURIComponent(kbId)}/docs/${encodeURIComponent(docId)}`, {
      method: 'DELETE',
      timeoutMs: TIMEOUT.fast,
    }),
}

export { ApiError }
