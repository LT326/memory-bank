<script setup lang="ts">
import { ref } from "vue";

import { TABS, TAB_LABELS, type TabKey } from "./tabs";

const activeTab = ref<TabKey>("profile");

function selectTab(tab: TabKey): void {
  activeTab.value = tab;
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
        <div class="pane-heading">聊天</div>
        <div class="placeholder">聊天区占位，将在 T5.2 接入流式对话。</div>
      </section>

      <aside class="memory-pane" data-testid="memory-pane" aria-label="记忆面板">
        <div class="pane-heading">记忆面板</div>
        <div class="tab-list" role="tablist" aria-label="记忆面板标签">
          <button
            v-for="tab in TABS"
            :key="tab"
            type="button"
            role="tab"
            class="tab-button"
            :class="{ 'tab-button-active': activeTab === tab }"
            :data-testid="`tab-${tab}`"
            :aria-selected="activeTab === tab"
            :tabindex="activeTab === tab ? 0 : -1"
            @click="selectTab(tab)"
          >
            {{ TAB_LABELS[tab] }}
          </button>
        </div>
        <div
          class="tab-panel"
          role="tabpanel"
          :data-testid="`panel-${activeTab}`"
          :aria-label="TAB_LABELS[activeTab]"
        >
          <div class="placeholder">{{ TAB_LABELS[activeTab] }}面板占位</div>
        </div>
      </aside>
    </main>
  </div>
</template>
