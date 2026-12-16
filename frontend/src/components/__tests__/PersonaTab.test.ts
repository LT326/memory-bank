import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Persona } from "../../api/types";
import { resetSessionStore, sessionState } from "../../state/sessionStore";
import PersonaTab from "../tabs/PersonaTab.vue";

function mockResponse(body: unknown, status = 200, statusText = ""): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    text: async () => (body === null ? "" : JSON.stringify(body)),
  } as unknown as Response;
}

const originalPersona: Persona = {
  name: "小忆",
  personality: "温和、耐心、记性好",
  style: "口语化、简洁",
  relationship: "长期陪伴的朋友",
  deep_thinking: true,
};

describe("PersonaTab", () => {
  let wrapper: VueWrapper | null = null;

  beforeEach(() => {
    resetSessionStore();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    wrapper?.unmount();
    wrapper = null;
    resetSessionStore();
    vi.unstubAllGlobals();
  });

  it("挂载加载 GET /api/persona 并回显字段与深度思考开关", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(mockResponse({ ...originalPersona, deep_thinking: false }));
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(PersonaTab);
    await flushPromises();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/persona");
    expect((fetchMock.mock.calls[0][1] as RequestInit | undefined)?.method).toBeUndefined();
    expect((wrapper.get('[data-testid="persona-name"]').element as HTMLInputElement).value).toBe(
      "小忆",
    );
    expect(
      (wrapper.get('[data-testid="persona-personality"]').element as HTMLTextAreaElement).value,
    ).toBe("温和、耐心、记性好");
    expect((wrapper.get('[data-testid="persona-style"]').element as HTMLTextAreaElement).value).toBe(
      "口语化、简洁",
    );
    expect(
      (wrapper.get('[data-testid="persona-relationship"]').element as HTMLTextAreaElement).value,
    ).toBe("长期陪伴的朋友");
    expect(
      (wrapper.get('[data-testid="persona-deep-thinking"]').element as HTMLInputElement).checked,
    ).toBe(false);
  });

  it("前端校验与后端一致：空值/超长不合法提示且不发 PUT", async () => {
    const fetchMock = vi.fn().mockResolvedValue(mockResponse(originalPersona));
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(PersonaTab);
    await flushPromises();

    const submit = async () => {
      await wrapper!.get("form").trigger("submit");
      await flushPromises();
    };

    await wrapper.get('[data-testid="persona-name"]').setValue("   ");
    await submit();
    expect(wrapper.get('[data-testid="persona-validation"]').text()).toBe("名字不能为空");

    await wrapper.get('[data-testid="persona-name"]').setValue("名".repeat(101));
    await submit();
    expect(wrapper.get('[data-testid="persona-validation"]').text()).toBe("名字不能超过 100 字");

    await wrapper.get('[data-testid="persona-name"]').setValue("小忆");
    await wrapper.get('[data-testid="persona-personality"]').setValue("  ");
    await submit();
    expect(wrapper.get('[data-testid="persona-validation"]').text()).toBe("性格不能为空");

    await wrapper.get('[data-testid="persona-personality"]').setValue("温和");
    await wrapper.get('[data-testid="persona-style"]').setValue("");
    await submit();
    expect(wrapper.get('[data-testid="persona-validation"]').text()).toBe("风格不能为空");

    await wrapper.get('[data-testid="persona-style"]').setValue("简洁");
    await wrapper.get('[data-testid="persona-relationship"]').setValue("关".repeat(2001));
    await submit();
    expect(wrapper.get('[data-testid="persona-validation"]').text()).toBe("关系不能超过 2000 字");

    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("保存提交裁剪后的五字段 PUT，成功提示并同步聊天开关", async () => {
    const saved: Persona = {
      name: "小忆二号",
      personality: "温和",
      style: "简洁",
      relationship: "测试伙伴",
      deep_thinking: false,
    };
    const fetchMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => {
      if (init?.method === "PUT") {
        return mockResponse(saved);
      }
      return mockResponse(originalPersona);
    });
    vi.stubGlobal("fetch", fetchMock);
    sessionState.deepThinkingEnabled = true;

    wrapper = mount(PersonaTab);
    await flushPromises();

    await wrapper.get('[data-testid="persona-name"]').setValue("  小忆二号  ");
    await wrapper.get('[data-testid="persona-personality"]').setValue(" 温和 ");
    await wrapper.get('[data-testid="persona-style"]').setValue(" 简洁 ");
    await wrapper.get('[data-testid="persona-relationship"]').setValue(" 测试伙伴 ");
    await wrapper.get('[data-testid="persona-deep-thinking"]').setValue(false);
    await wrapper.get("form").trigger("submit");
    await flushPromises();

    expect(fetchMock).toHaveBeenCalledTimes(2);
    const [url, init] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(url).toBe("/api/persona");
    expect(init.method).toBe("PUT");
    expect(JSON.parse(String(init.body))).toEqual(saved);
    expect(wrapper.get('[data-testid="persona-success"]').text()).toBe("已保存，立即生效");
    expect(wrapper.find('[data-testid="persona-error"]').exists()).toBe(false);
    expect((wrapper.get('[data-testid="persona-name"]').element as HTMLInputElement).value).toBe(
      "小忆二号",
    );
    expect(sessionState.deepThinkingEnabled).toBe(false);
  });

  it("保存中禁用按钮，完成后恢复", async () => {
    let resolvePut!: (response: Response) => void;
    const fetchMock = vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
      if (init?.method === "PUT") {
        return new Promise<Response>((resolve) => {
          resolvePut = resolve;
        });
      }
      return Promise.resolve(mockResponse(originalPersona));
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(PersonaTab);
    await flushPromises();
    await wrapper.get("form").trigger("submit");
    await wrapper.vm.$nextTick();

    const saveButton = wrapper.get('[data-testid="persona-save"]');
    expect(saveButton.attributes("disabled")).toBeDefined();
    expect(saveButton.text()).toBe("保存中…");

    resolvePut(mockResponse(originalPersona));
    await flushPromises();
    expect(saveButton.attributes("disabled")).toBeUndefined();
    expect(saveButton.text()).toBe("保存");
  });

  it("422 显示后端 detail，保存失败后按钮可重试", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(mockResponse(originalPersona))
      .mockResolvedValueOnce(
        mockResponse({ detail: "name 不能为空" }, 422, "Unprocessable Entity"),
      );
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(PersonaTab);
    await flushPromises();
    await wrapper.get('[data-testid="persona-name"]').setValue("小忆");
    await wrapper.get("form").trigger("submit");
    await flushPromises();

    expect(wrapper.get('[data-testid="persona-error"]').text()).toBe("name 不能为空");
    expect(wrapper.find('[data-testid="persona-success"]').exists()).toBe(false);
    expect(wrapper.get('[data-testid="persona-save"]').attributes("disabled")).toBeUndefined();
  });

  it("保存网络错误显示可读提示", async () => {
    const fetchMock = vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
      if (init?.method === "PUT") {
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      return Promise.resolve(mockResponse(originalPersona));
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(PersonaTab);
    await flushPromises();
    await wrapper.get("form").trigger("submit");
    await flushPromises();

    expect(wrapper.get('[data-testid="persona-error"]').text()).toBe(
      "无法连接后端服务，请检查网络或后端是否启动",
    );
  });

  it("加载失败显示错误与重试，重试成功后回显表单", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(mockResponse({ detail: "服务异常" }, 500, "Internal Server Error"))
      .mockResolvedValueOnce(mockResponse(originalPersona));
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(PersonaTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="persona-load-error"]').text()).toContain("服务异常");

    await wrapper.get('[data-testid="persona-retry"]').trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-testid="persona-load-error"]').exists()).toBe(false);
    expect((wrapper.get('[data-testid="persona-name"]').element as HTMLInputElement).value).toBe(
      "小忆",
    );
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
