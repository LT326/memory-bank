<script setup lang="ts">
import { onMounted, ref } from "vue";

import FactCard from "../FactCard.vue";
import {
  memoryState,
  refreshProfile,
  setProfileFilter,
  withdrawFact,
  type ProfileFilter,
} from "../../state/memoryStore";

const FILTERS: Array<{ value: ProfileFilter; label: string }> = [
  { value: "all", label: "全部" },
  { value: "active", label: "有效" },
  { value: "superseded", label: "已替代" },
  { value: "retracted", label: "已撤回" },
];

const deletingId = ref<number | null>(null);
const notice = ref<string | null>(null);
const actionError = ref<string | null>(null);

onMounted(() => {
  void refreshProfile();
});

async function onSelectFilter(filter: ProfileFilter): Promise<void> {
  notice.value = null;
  actionError.value = null;
  await setProfileFilter(filter);
}

async function onRefresh(): Promise<void> {
  notice.value = null;
  actionError.value = null;
  await refreshProfile();
}

async function onConfirmDelete(factId: number): Promise<void> {
  if (deletingId.value !== null) {
    return;
  }
  deletingId.value = factId;
  notice.value = null;
  actionError.value = null;
  const result = await withdrawFact(factId);
  deletingId.value = null;
  if (result.ok) {
    notice.value = "已撤回该事实";
    return;
  }
  if (result.conflict) {
    notice.value = result.message;
  } else {
    actionError.value = result.message;
  }
}
</script>

<template>
  <div class="profile-tab" data-testid="profile-tab">
    <div class="panel-title">用户档案</div>

    <div class="toolbar-row">
      <div class="filter-group" role="group" aria-label="状态筛选">
        <button
          v-for="option in FILTERS"
          :key="option.value"
          type="button"
          class="filter-button"
          :class="{ 'filter-button-active': memoryState.profileFilter === option.value }"
          :data-testid="`profile-filter-${option.value}`"
          :aria-pressed="memoryState.profileFilter === option.value"
          @click="onSelectFilter(option.value)"
        >
          {{ option.label }}
        </button>
      </div>
      <button
        type="button"
        class="ghost-button"
        data-testid="profile-refresh"
        :disabled="memoryState.profileLoading"
        @click="onRefresh"
      >
        刷新
      </button>
    </div>

    <div v-if="notice" class="inline-notice" data-testid="profile-notice">{{ notice }}</div>
    <div v-if="actionError" class="inline-error" data-testid="profile-action-error">
      {{ actionError }}
    </div>

    <div v-if="memoryState.profileError" class="inline-error" data-testid="profile-error">
      <span>{{ memoryState.profileError }}</span>
      <button type="button" class="link-button" data-testid="profile-retry" @click="onRefresh">
        重试
      </button>
    </div>
    <div
      v-else-if="memoryState.profileLoading && memoryState.profileItems.length === 0"
      class="placeholder"
      data-testid="profile-loading"
    >
      加载中…
    </div>
    <div
      v-else-if="memoryState.profileItems.length === 0"
      class="placeholder"
      data-testid="profile-empty"
    >
      暂无档案事实
    </div>
    <div v-else class="fact-list" data-testid="fact-list">
      <FactCard
        v-for="fact in memoryState.profileItems"
        :key="fact.id"
        :fact="fact"
        :deleting="deletingId === fact.id"
        @confirm-delete="onConfirmDelete(fact.id)"
      />
    </div>
  </div>
</template>
