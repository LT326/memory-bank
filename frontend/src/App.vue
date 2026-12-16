<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from "vue";

import ChatPanel from "./components/ChatPanel.vue";
import MemoryActivityBar from "./components/MemoryActivityBar.vue";
import PersonaTab from "./components/tabs/PersonaTab.vue";
import ProfileTab from "./components/tabs/ProfileTab.vue";
import ReflectionTab from "./components/tabs/ReflectionTab.vue";
import SearchTab from "./components/tabs/SearchTab.vue";
import ShortTermTab from "./components/tabs/ShortTermTab.vue";
import { startMemoryEvents, stopMemoryEvents } from "./state/memoryStore";
import { TABS, TAB_LABELS, type TabKey } from "./tabs";

const activeTab = ref<TabKey>("profile");

onMounted(() => {
  startMemoryEvents();
});

onBeforeUnmount(() => {
  stopMemoryEvents();
});

function selectTab(tab: TabKey): void {
  activeTab.value = tab;
}

function onTabKeydown(event: KeyboardEvent, index: number): void {
  let next: number;
  if (event.key === "ArrowRight") {
    next = (index + 1) % TABS.length;
  } else if (event.key === "ArrowLeft") {
    next = (index - 1 + TABS.length) % TABS.length;
  } else if (event.key === "Home") {
    next = 0;
  } else if (event.key === "End") {
    next = TABS.length - 1;
  } else {
    return;
  }
  event.preventDefault();
  const tab = TABS[next];
  selectTab(tab);
  document.querySelector<HTMLButtonElement>(`[data-testid="tab-${tab}"]`)?.focus();
}
</script>

<template>
  <div class="app-shell">
    <header class="app-header">
      <h1 class="app-title">Memory Bank</h1>
      <span class="app-subtitle">三层记忆 · 长期陪伴</span>
    </header>

    <main class="workspace">
      <section class="chat-pane" data-testid="chat-pane" aria-label="聊天区">
        <ChatPanel />
      </section>

      <aside class="memory-pane" data-testid="memory-pane" aria-label="记忆面板">
        <MemoryActivityBar />
        <div class="pane-heading">记忆面板</div>
        <div class="tab-list" role="tablist" aria-label="记忆面板标签">
          <button
            v-for="(tab, index) in TABS"
            :key="tab"
            :id="`tab-${tab}`"
            type="button"
            role="tab"
            class="tab-button"
            :class="{ 'tab-button-active': activeTab === tab }"
            :data-testid="`tab-${tab}`"
            :aria-selected="activeTab === tab"
            :aria-controls="`panel-${tab}`"
            :tabindex="activeTab === tab ? 0 : -1"
            @click="selectTab(tab)"
            @keydown="onTabKeydown($event, index)"
          >
            {{ TAB_LABELS[tab] }}
          </button>
        </div>
        <div
          :id="`panel-${activeTab}`"
          class="tab-panel"
          role="tabpanel"
          :data-testid="`panel-${activeTab}`"
          :aria-labelledby="`tab-${activeTab}`"
        >
          <ProfileTab v-if="activeTab === 'profile'" />
          <ShortTermTab v-else-if="activeTab === 'short_term'" />
          <SearchTab v-else-if="activeTab === 'search'" />
          <ReflectionTab v-else-if="activeTab === 'reflection'" />
          <PersonaTab v-else-if="activeTab === 'persona'" />
          <div v-else class="placeholder">{{ TAB_LABELS[activeTab] }}面板占位</div>
        </div>
      </aside>
    </main>
  </div>
</template>
