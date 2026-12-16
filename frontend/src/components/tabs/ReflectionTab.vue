<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";

import { memoryState, refreshReflection } from "../../state/memoryStore";
import { sessionState } from "../../state/sessionStore";
import { formatLocalDateTime, staleWarning } from "../../utils/format";

const currentSessionId = computed(() => sessionState.currentSessionId);
const data = computed(() => {
  const id = currentSessionId.value;
  if (id === null || memoryState.reflectionSessionId !== id) {
    return null;
  }
  return memoryState.reflectionData;
});
const loading = computed(
  () =>
    memoryState.reflectionLoading && memoryState.reflectionSessionId === currentSessionId.value,
);
const error = computed(() => {
  const id = currentSessionId.value;
  if (id === null || memoryState.reflectionSessionId !== id) {
    return null;
  }
  return memoryState.reflectionError;
});
const latest = computed(() => data.value?.latest ?? null);
const historyVersions = computed(() => {
  const versions = data.value?.versions ?? [];
  const latestId = latest.value?.id ?? null;
  return versions.filter((item) => item.id !== latestId);
});

const expandedIds = ref<number[]>([]);

function load(): void {
  const id = currentSessionId.value;
  if (id !== null) {
    void refreshReflection(id);
  }
}

onMounted(load);

watch(currentSessionId, (id, oldId) => {
  if (id !== oldId) {
    expandedIds.value = [];
  }
  if (id !== null && id !== oldId) {
    void refreshReflection(id);
  }
});

function toggle(id: number): void {
  if (expandedIds.value.includes(id)) {
    expandedIds.value = expandedIds.value.filter((item) => item !== id);
  } else {
    expandedIds.value = [...expandedIds.value, id];
  }
}

function isExpanded(id: number): boolean {
  return expandedIds.value.includes(id);
}
</script>

<template>
  <div class="reflection-tab" data-testid="reflection-tab">
    <div class="panel-title-row">
      <div class="panel-title">反思画像</div>
      <button
        type="button"
        class="ghost-button"
        data-testid="reflection-refresh"
        :disabled="currentSessionId === null || loading"
        @click="load"
      >
        刷新
      </button>
    </div>

    <div
      v-if="currentSessionId === null"
      class="placeholder"
      data-testid="reflection-no-session"
    >
      请先在左侧选择或开始一个会话
    </div>

    <template v-else>
      <div v-if="error" class="inline-error" data-testid="reflection-error">
        <span>{{ error }}</span>
        <button type="button" class="link-button" data-testid="reflection-retry" @click="load">
          重试
        </button>
      </div>

      <div v-else-if="loading && !data" class="placeholder" data-testid="reflection-loading">
        加载中…
      </div>

      <template v-else-if="data">
        <div
          v-if="!latest"
          class="placeholder"
          data-testid="reflection-empty"
        >
          暂无反思画像（每 10 轮生成）
        </div>

        <template v-else>
          <section class="reflection-latest" data-testid="reflection-latest">
            <div class="reflection-latest-head">
              <span class="version-badge" data-testid="reflection-latest-version">
                v{{ latest.version }}
              </span>
              <span class="reflection-range" data-testid="reflection-latest-range">
                覆盖区间 {{ latest.range_start }}–{{ latest.range_end }}
              </span>
              <span class="reflection-time" data-testid="reflection-latest-time">
                {{ formatLocalDateTime(latest.created_at) }}
              </span>
            </div>
            <div
              v-if="latest.stale"
              class="stale-warning"
              data-testid="reflection-latest-stale"
            >
              {{ staleWarning(latest.stale_reason) }}
            </div>
            <div class="content-pre reflection-content" data-testid="reflection-latest-content">
              {{ latest.content }}
            </div>
          </section>

          <div class="reflection-history" data-testid="reflection-history">
            <div class="section-subtitle">历史版本（{{ historyVersions.length }}）</div>
            <div
              v-if="historyVersions.length === 0"
              class="placeholder"
              data-testid="reflection-history-empty"
            >
              暂无历史版本
            </div>
            <div v-else class="reflection-history-list">
              <div
                v-for="item in historyVersions"
                :key="item.id"
                class="reflection-history-item"
                data-testid="reflection-history-item"
                :data-version="item.version"
              >
                <button
                  type="button"
                  class="reflection-history-header"
                  data-testid="reflection-history-toggle"
                  :aria-expanded="isExpanded(item.id)"
                  @click="toggle(item.id)"
                >
                  <span class="history-version">版本 v{{ item.version }}</span>
                  <span>覆盖区间 {{ item.range_start }}–{{ item.range_end }}</span>
                  <span class="reflection-time">{{ formatLocalDateTime(item.created_at) }}</span>
                  <span v-if="item.stale" class="stale-badge">失效</span>
                </button>
                <div
                  v-if="isExpanded(item.id)"
                  class="reflection-history-body"
                  data-testid="reflection-history-body"
                >
                  <div class="content-pre" data-testid="reflection-history-content">
                    {{ item.content }}
                  </div>
                  <div class="reflection-history-meta" data-testid="reflection-history-stale-reason">
                    stale_reason：{{ item.stale_reason ?? "—" }}
                  </div>
                  <div
                    v-if="item.stale"
                    class="stale-warning"
                    data-testid="reflection-history-stale-warning"
                  >
                    {{ staleWarning(item.stale_reason) }}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </template>
      </template>
    </template>
  </div>
</template>
