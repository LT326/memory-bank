<script setup lang="ts">
import { computed, onMounted, watch } from "vue";

import { memoryState, refreshShortTerm } from "../../state/memoryStore";
import { sessionState } from "../../state/sessionStore";
import { formatLocalDateTime, staleWarning } from "../../utils/format";

const currentSessionId = computed(() => sessionState.currentSessionId);
const data = computed(() => {
  const id = currentSessionId.value;
  if (id === null || memoryState.shortTermSessionId !== id) {
    return null;
  }
  return memoryState.shortTermData;
});
const loading = computed(
  () =>
    memoryState.shortTermLoading && memoryState.shortTermSessionId === currentSessionId.value,
);
const error = computed(() => {
  const id = currentSessionId.value;
  if (id === null || memoryState.shortTermSessionId !== id) {
    return null;
  }
  return memoryState.shortTermError;
});

function load(): void {
  const id = currentSessionId.value;
  if (id !== null) {
    void refreshShortTerm(id);
  }
}

onMounted(load);

watch(currentSessionId, (id, oldId) => {
  if (id !== null && id !== oldId) {
    void refreshShortTerm(id);
  }
});

function roleLabel(role: string): string {
  if (role === "user") {
    return "用户";
  }
  if (role === "assistant") {
    return "助手";
  }
  return role;
}
</script>

<template>
  <div class="short-term-tab" data-testid="short-term-tab">
    <div class="panel-title-row">
      <div class="panel-title">短期记忆</div>
      <button
        type="button"
        class="ghost-button"
        data-testid="short-term-refresh"
        :disabled="currentSessionId === null || loading"
        @click="load"
      >
        刷新
      </button>
    </div>

    <div
      v-if="currentSessionId === null"
      class="placeholder"
      data-testid="short-term-no-session"
    >
      请先在左侧选择或开始一个会话
    </div>

    <template v-else>
      <div v-if="error" class="inline-error" data-testid="short-term-error">
        <span>{{ error }}</span>
        <button type="button" class="link-button" data-testid="short-term-retry" @click="load">
          重试
        </button>
      </div>

      <div v-else-if="loading && !data" class="placeholder" data-testid="short-term-loading">
        加载中…
      </div>

      <template v-else-if="data">
        <div class="short-term-header" data-testid="short-term-version">
          {{
            data.summary_version !== null
              ? `当前摘要版本 v${data.summary_version}`
              : "暂无摘要"
          }}
        </div>

        <section v-if="data.summary" class="summary-card" data-testid="summary-card">
          <div class="summary-card-head">
            <span class="version-badge" data-testid="summary-version">v{{ data.summary.version }}</span>
            <span class="summary-range" data-testid="summary-range">
              覆盖区间 {{ data.summary.range_start }}–{{ data.summary.range_end }}
            </span>
            <span class="summary-time" data-testid="summary-created-at">
              {{ formatLocalDateTime(data.summary.created_at) }}
            </span>
          </div>
          <div v-if="data.summary.stale" class="stale-warning" data-testid="summary-stale">
            {{ staleWarning(data.summary.stale_reason) }}
          </div>
          <dl class="summary-fields">
            <div class="summary-field">
              <dt>topic</dt>
              <dd class="content-pre" data-field="topic">{{ data.summary.topic }}</dd>
            </div>
            <div class="summary-field">
              <dt>open_items</dt>
              <dd class="content-pre" data-field="open_items">{{ data.summary.open_items }}</dd>
            </div>
            <div class="summary-field">
              <dt>tone</dt>
              <dd class="content-pre" data-field="tone">{{ data.summary.tone }}</dd>
            </div>
          </dl>
        </section>
        <div v-else class="placeholder" data-testid="summary-empty">
          暂无滚动摘要（溢出攒够一批后生成）
        </div>

        <div class="window-block" data-testid="window-block">
          <div class="section-subtitle">窗口（{{ data.window.length }} 条）</div>
          <div v-if="data.window.length === 0" class="placeholder" data-testid="window-empty">
            窗口为空
          </div>
          <div v-else class="window-list" data-testid="window-list">
            <div
              v-for="(message, index) in data.window"
              :key="`${message.turn_id}-${message.role}-${index}`"
              class="window-message"
              :class="{ 'window-message-user': message.role === 'user' }"
              data-testid="window-message"
              :data-turn-index="message.turn_index"
              :data-role="message.role"
            >
              <div class="window-message-head">
                第 {{ message.turn_index }} 轮 · {{ roleLabel(message.role) }}
              </div>
              <div class="window-message-content content-pre">{{ message.content }}</div>
            </div>
          </div>
        </div>
      </template>
    </template>
  </div>
</template>
