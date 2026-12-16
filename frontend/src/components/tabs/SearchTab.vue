<script setup lang="ts">
import { computed, ref } from "vue";

import RecallCard from "../RecallCard.vue";
import { memoryState, runSearch } from "../../state/memoryStore";
import { formatTimeRange } from "../../utils/format";

const input = ref(memoryState.searchLastQuery);

const counts = computed(() => {
  const items = memoryState.searchResult?.items ?? [];
  return {
    total: items.length,
    selected: items.filter((item) => item.selected).length,
    rejected: items.filter((item) => !item.kept_by_floor).length,
  };
});

function submit(): void {
  if (memoryState.searchLoading) {
    return;
  }
  void runSearch(input.value);
}

function retry(): void {
  if (!memoryState.searchLastQuery || memoryState.searchLoading) {
    return;
  }
  void runSearch(memoryState.searchLastQuery);
}
</script>

<template>
  <div class="search-tab" data-testid="search-tab">
    <div class="panel-title">情景检索</div>
    <p class="hint-text">手动搜索不触发改写、不写召回计数。</p>

    <form class="search-form" @submit.prevent="submit">
      <input
        v-model="input"
        type="text"
        class="search-input"
        data-testid="search-input"
        placeholder="输入检索词，如：昨天聊的电影、SKU-20261208-A7"
        :disabled="memoryState.searchLoading"
        @keydown.enter.prevent="submit"
      />
      <button
        type="submit"
        class="send-button search-submit"
        data-testid="search-button"
        :disabled="memoryState.searchLoading"
      >
        搜索
      </button>
    </form>

    <div v-if="memoryState.searchError" class="inline-error" data-testid="search-error">
      <span>{{ memoryState.searchError }}</span>
      <button
        v-if="memoryState.searchLastQuery && !memoryState.searchLoading"
        type="button"
        class="link-button"
        data-testid="search-retry"
        @click="retry"
      >
        重试
      </button>
    </div>

    <div v-if="memoryState.searchLoading" class="placeholder" data-testid="search-loading">
      检索中…
    </div>

    <template v-else-if="memoryState.searchResult">
      <div class="search-summary" data-testid="search-summary">
        <div class="search-summary-row">
          <span class="summary-label">query</span>
          <span data-testid="search-query">{{ memoryState.searchResult.query }}</span>
        </div>
        <div class="search-summary-row">
          <span class="summary-label">检索式</span>
          <span data-testid="search-queries">
            {{
              memoryState.searchResult.queries.length
                ? memoryState.searchResult.queries.join(" / ")
                : "—"
            }}
          </span>
        </div>
        <div class="search-summary-row">
          <span class="summary-label">时间窗</span>
          <span data-testid="search-time-range">
            {{ formatTimeRange(memoryState.searchResult.time_range) }}
          </span>
        </div>
        <div class="search-counts" data-testid="search-counts">
          候选 {{ counts.total }} 条 · top-k 入选 {{ counts.selected }} 条 · 未过门槛
          {{ counts.rejected }} 条
        </div>
      </div>

      <div
        v-if="memoryState.searchResult.items.length === 0"
        class="placeholder"
        data-testid="search-empty"
      >
        未找到候选
      </div>
      <div v-else class="recall-card-list" data-testid="search-results">
        <RecallCard
          v-for="item in memoryState.searchResult.items"
          :key="`${item.kind}-${item.pk}`"
          :item="item"
        />
      </div>
    </template>

    <div v-else-if="!memoryState.searchError" class="placeholder" data-testid="search-guide">
      输入检索词开始搜索。
    </div>
  </div>
</template>
