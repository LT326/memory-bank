<script setup lang="ts">
import { onMounted, reactive, ref } from "vue";

import { fetchPersona, savePersona } from "../../api/endpoints";
import { ApiError } from "../../api/http";
import type { PersonaPayload } from "../../api/types";
import { setDeepThinking } from "../../state/sessionStore";

const NAME_MAX = 100;
const FIELD_MAX = 2000;

const form = reactive<PersonaPayload>({
  name: "",
  personality: "",
  style: "",
  relationship: "",
  deep_thinking: true,
});

const loading = ref(false);
const loadError = ref<string | null>(null);
const saving = ref(false);
const validationError = ref<string | null>(null);
const saveError = ref<string | null>(null);
const saveSuccess = ref<string | null>(null);

function errorText(error: unknown, fallback: string): string {
  if (error instanceof ApiError) {
    return error.detail;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return fallback;
}

function applyPersona(persona: PersonaPayload): void {
  form.name = persona.name;
  form.personality = persona.personality;
  form.style = persona.style;
  form.relationship = persona.relationship;
  form.deep_thinking = persona.deep_thinking;
}

async function loadPersona(): Promise<void> {
  loading.value = true;
  loadError.value = null;
  try {
    applyPersona(await fetchPersona());
  } catch (error) {
    loadError.value = errorText(error, "加载人设失败，请稍后重试");
  } finally {
    loading.value = false;
  }
}

onMounted(() => {
  void loadPersona();
});

function charLength(value: string): number {
  return Array.from(value).length;
}

function validate(): string | null {
  const name = form.name.trim();
  if (!name) {
    return "名字不能为空";
  }
  if (charLength(name) > NAME_MAX) {
    return `名字不能超过 ${NAME_MAX} 字`;
  }
  const fields: Array<{ label: string; value: string }> = [
    { label: "性格", value: form.personality.trim() },
    { label: "风格", value: form.style.trim() },
    { label: "关系", value: form.relationship.trim() },
  ];
  for (const field of fields) {
    if (!field.value) {
      return `${field.label}不能为空`;
    }
    if (charLength(field.value) > FIELD_MAX) {
      return `${field.label}不能超过 ${FIELD_MAX} 字`;
    }
  }
  return null;
}

async function onSubmit(): Promise<void> {
  if (saving.value) {
    return;
  }
  validationError.value = null;
  saveError.value = null;
  saveSuccess.value = null;
  const message = validate();
  if (message) {
    validationError.value = message;
    return;
  }
  saving.value = true;
  try {
    const saved = await savePersona({
      name: form.name.trim(),
      personality: form.personality.trim(),
      style: form.style.trim(),
      relationship: form.relationship.trim(),
      deep_thinking: form.deep_thinking,
    });
    applyPersona(saved);
    setDeepThinking(saved.deep_thinking);
    saveSuccess.value = "已保存，立即生效";
  } catch (error) {
    saveError.value = errorText(error, "保存失败，请稍后重试");
  } finally {
    saving.value = false;
  }
}
</script>

<template>
  <div class="persona-tab" data-testid="persona-tab">
    <div class="panel-title">人设设置</div>

    <div v-if="loadError" class="inline-error" data-testid="persona-load-error">
      <span>{{ loadError }}</span>
      <button type="button" class="link-button" data-testid="persona-retry" @click="loadPersona">
        重试
      </button>
    </div>

    <div v-else-if="loading" class="placeholder" data-testid="persona-loading">加载中…</div>

    <form v-else class="persona-form" @submit.prevent="onSubmit">
      <label class="form-field">
        <span class="form-label">名字</span>
        <input
          v-model="form.name"
          type="text"
          class="form-input"
          data-testid="persona-name"
          placeholder="请输入助手名字"
        />
      </label>

      <label class="form-field">
        <span class="form-label">性格</span>
        <textarea
          v-model="form.personality"
          class="form-input"
          data-testid="persona-personality"
          rows="3"
        ></textarea>
      </label>

      <label class="form-field">
        <span class="form-label">风格</span>
        <textarea
          v-model="form.style"
          class="form-input"
          data-testid="persona-style"
          rows="2"
        ></textarea>
      </label>

      <label class="form-field">
        <span class="form-label">关系</span>
        <textarea
          v-model="form.relationship"
          class="form-input"
          data-testid="persona-relationship"
          rows="2"
        ></textarea>
      </label>

      <label class="thinking-toggle persona-deep-thinking">
        <input v-model="form.deep_thinking" type="checkbox" data-testid="persona-deep-thinking" />
        <span>深度思考默认开启</span>
      </label>

      <div v-if="validationError" class="inline-error" data-testid="persona-validation">
        {{ validationError }}
      </div>
      <div v-if="saveError" class="inline-error" data-testid="persona-error">{{ saveError }}</div>
      <div v-if="saveSuccess" class="inline-success" data-testid="persona-success">
        {{ saveSuccess }}
      </div>

      <div class="persona-actions">
        <button
          type="submit"
          class="send-button"
          data-testid="persona-save"
          :disabled="saving"
        >
          {{ saving ? "保存中…" : "保存" }}
        </button>
      </div>
    </form>
  </div>
</template>
