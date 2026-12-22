"use client";
import { create } from "zustand";
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware";
import { getMessages, listConversations } from "@/lib/conversations";
import type {
  AssistantMessage, ConversationSummary, Message, Mode, Session, StoredMessage,
} from "@/lib/types";

const MAX_SESSIONS = 40;

/**
 * localStorage 写入节流（尾部合并）。T4 起消息正文只存在服务端，
 * 本地只留界面偏好（体积很小），保留节流是为了避免频繁同步写。
 */
function throttledStorage(delay = 400): StateStorage {
  const pending = new Map<string, string>();
  let timer: ReturnType<typeof setTimeout> | null = null;
  const flush = () => {
    timer = null;
    for (const [k, v] of pending) {
      try { localStorage.setItem(k, v); } catch { /* 配额满时放弃本次写入 */ }
    }
    pending.clear();
  };
  return {
    getItem: (name) => (typeof window === "undefined" ? null : localStorage.getItem(name)),
    setItem: (name, value) => {
      pending.set(name, value);
      if (timer == null) timer = setTimeout(flush, delay);
    },
    removeItem: (name) => {
      pending.delete(name);
      if (typeof window !== "undefined") localStorage.removeItem(name);
    },
  };
}

/** 右侧面板：要么看某条回答的证据，要么读某篇论文。 */
export type Panel =
  | { kind: "evidence"; sessionId: string; messageId: string; eid: string | null }
  | { kind: "paper"; paperId: string }
  | null;

/** 服务端会话 → 本地 Session（消息在打开时再拉）。 */
export function toSession(c: ConversationSummary): Session {
  return {
    id: c.id, title: c.title, remote: true,
    createdAt: Date.parse(c.created_at) || Date.now(),
    updatedAt: Date.parse(c.updated_at) || Date.now(),
    messages: [],
  };
}

/** 服务端消息 → 本地 Message（assistant 的 citations 还原成 claims/evidence）。 */
export function toMessages(stored: StoredMessage[]): Message[] {
  const out: Message[] = [];
  let lastQuestion = "";
  for (const m of stored) {
    if (m.role === "user") {
      lastQuestion = m.content;
      out.push({ id: m.id, role: "user", text: m.content });
      continue;
    }
    const c = m.citations ?? {};
    const interrupted = !!c.interrupted;
    const msg: AssistantMessage = {
      id: m.id, role: "assistant", mode: "qa", question: lastQuestion, text: m.content,
      status: interrupted ? "stopped" : "done",
      claims: c.claims, trust: m.trust ?? undefined, evidence: c.evidence,
    };
    out.push(msg);
  }
  return out;
}

interface AppState {
  sessions: Session[];
  currentId: string | null;
  mode: Mode;
  model: string | null;
  collection: string | null; // 提问范围；null = 全部文献
  theme: "light" | "dark";
  sidebarOpen: boolean;
  panel: Panel;
  plansOpen: boolean;   // 套餐弹窗
  uploadOpen: boolean;  // 导入弹窗

  newSession: () => void;
  openSession: (id: string) => void;
  renameSession: (id: string, title: string) => void;
  deleteSession: (id: string) => void;
  /** 追加消息；没有当前会话时新建一个本地会话。返回会话 id。 */
  append: (msgs: Message[], title?: string) => string;
  patchMessage: (sessionId: string, messageId: string, patch: Partial<AssistantMessage> | ((m: AssistantMessage) => Partial<AssistantMessage>)) => void;
  /** 用服务端列表替换本地会话（保留本地尚未落库的研究会话）。 */
  hydrateSessions: (list: ConversationSummary[]) => void;
  /** 把本地临时消息 id 换成服务端返回的 id。 */
  rekeyMessage: (sessionId: string, oldId: string, newId: string) => void;
  /** 拉取某个服务端会话的消息并写入本地（已有消息则跳过）。 */
  loadMessages: (id: string) => Promise<void>;
  /** 新建一个已落库的服务端会话并设为当前。 */
  addRemoteSession: (c: ConversationSummary) => void;

  setMode: (m: Mode) => void;
  setModel: (m: string | null) => void;
  setCollection: (c: string | null) => void;
  setTheme: (t: "light" | "dark") => void;
  setSidebarOpen: (v: boolean) => void;
  setPanel: (p: Panel) => void;
  setPlansOpen: (v: boolean) => void;
  setUploadOpen: (v: boolean) => void;
}

export const useApp = create<AppState>()(
  persist(
    (set, get) => ({
      sessions: [],
      currentId: null,
      mode: "qa",
      model: null,
      collection: null,
      theme: "light",
      sidebarOpen: true,
      panel: null,
      plansOpen: false,
      uploadOpen: false,

      newSession: () => set({ currentId: null, panel: null }),
      openSession: (id) => set({ currentId: id, panel: null }),
      renameSession: (id, title) =>
        set((s) => ({ sessions: s.sessions.map((x) => (x.id === id ? { ...x, title } : x)) })),
      deleteSession: (id) =>
        set((s) => ({
          sessions: s.sessions.filter((x) => x.id !== id),
          currentId: s.currentId === id ? null : s.currentId,
          panel: s.panel?.kind === "evidence" && s.panel.sessionId === id ? null : s.panel,
        })),

      append: (msgs, title) => {
        const now = Date.now();
        let id = get().currentId;
        if (!id || !get().sessions.some((x) => x.id === id)) {
          id = `local-${now.toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
          const session: Session = { id, title: title ?? "新对话", createdAt: now, updatedAt: now, messages: msgs };
          set((s) => ({ sessions: [session, ...s.sessions].slice(0, MAX_SESSIONS), currentId: id }));
          return id;
        }
        set((s) => ({
          sessions: s.sessions
            .map((x) => (x.id === id ? { ...x, updatedAt: now, messages: [...x.messages, ...msgs] } : x))
            .sort((a, b) => b.updatedAt - a.updatedAt),
        }));
        return id;
      },

      patchMessage: (sessionId, messageId, patch) =>
        set((s) => ({
          sessions: s.sessions.map((x) =>
            x.id !== sessionId
              ? x
              : {
                  ...x,
                  messages: x.messages.map((m) =>
                    m.id === messageId && m.role === "assistant"
                      ? { ...m, ...(typeof patch === "function" ? patch(m) : patch) }
                      : m,
                  ),
                },
          ),
        })),

      rekeyMessage: (sessionId, oldId, newId) =>
        set((s) => ({
          sessions: s.sessions.map((x) =>
            x.id !== sessionId
              ? x
              : { ...x, messages: x.messages.map((m) => (m.id === oldId ? { ...m, id: newId } : m)) },
          ),
        })),

      hydrateSessions: (list) =>
        set((s) => {
          const byId = new Map(s.sessions.map((x) => [x.id, x]));
          const remote = list.map((c) => {
            const local = byId.get(c.id);
            const base = toSession(c);
            return local ? { ...base, messages: local.messages } : base;
          });
          const localOnly = s.sessions.filter((x) => !x.remote);
          const merged = [...remote, ...localOnly]
            .sort((a, b) => b.updatedAt - a.updatedAt)
            .slice(0, MAX_SESSIONS);
          return { sessions: merged };
        }),

      loadMessages: async (id) => {
        const cur = get().sessions.find((x) => x.id === id);
        if (!cur || !cur.remote || cur.messages.length > 0) return;
        try {
          const stored = await getMessages(id);
          useApp.setState((s) => ({
            sessions: s.sessions.map((x) =>
              x.id === id && x.messages.length === 0 ? { ...x, messages: toMessages(stored) } : x,
            ),
          }));
        } catch { /* 拉取失败保持空态，可重试 */ }
      },

      addRemoteSession: (c) =>
        set((s) => ({
          sessions: [toSession(c), ...s.sessions.filter((x) => x.id !== c.id)].slice(0, MAX_SESSIONS),
          currentId: c.id,
          panel: null,
        })),

      setMode: (mode) => set({ mode }),
      setModel: (model) => set({ model }),
      setCollection: (collection) => set({ collection }),
      setTheme: (theme) => set({ theme }),
      setSidebarOpen: (sidebarOpen) => set({ sidebarOpen }),
      setPanel: (panel) => set({ panel }),
      setPlansOpen: (plansOpen) => set({ plansOpen }),
      setUploadOpen: (uploadOpen) => set({ uploadOpen }),
    }),
    {
      name: "scholarlens",
      version: 2,
      storage: createJSONStorage(() => throttledStorage()),
      // v1 把整份 sessions 存在本地；v2 起消息正文只在服务端，本地只留界面偏好
      migrate: (persisted) => {
        const p = (persisted ?? {}) as Record<string, unknown>;
        return {
          currentId: p.currentId ?? null, mode: p.mode ?? "qa", model: p.model ?? null,
          collection: p.collection ?? null, theme: p.theme ?? "light",
          sidebarOpen: p.sidebarOpen ?? true,
        } as unknown as AppState;
      },
      partialize: (s) => ({
        currentId: s.currentId, mode: s.mode, model: s.model,
        collection: s.collection, theme: s.theme, sidebarOpen: s.sidebarOpen,
      }),
    },
  ),
);

export const useCurrentSession = () =>
  useApp((s) => s.sessions.find((x) => x.id === s.currentId) ?? null);

/** 启动/登录后从服务端恢复会话列表。 */
export async function syncSessions(): Promise<void> {
  try {
    const list = await listConversations();
    useApp.getState().hydrateSessions(list);
    const cur = useApp.getState().currentId;
    if (cur) await useApp.getState().loadMessages(cur);
  } catch { /* 未登录或网络失败：保持空列表 */ }
}
