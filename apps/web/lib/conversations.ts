"use client";
import { ApiError, authFetch, readError } from "./auth";
import type { ConversationSummary, QADone, StoredMessage } from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await authFetch(url, init);
  if (!r.ok) throw await readError(r);
  return r.json() as Promise<T>;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  ...(body === undefined ? {} : { body: JSON.stringify(body) }),
});

export const listConversations = () => req<ConversationSummary[]>("/api/conversations");

export const createConversation = (title?: string) =>
  req<ConversationSummary>("/api/conversations", json("POST", title ? { title } : {}));

export const getMessages = (id: string) =>
  req<StoredMessage[]>(`/api/conversations/${encodeURIComponent(id)}/messages`);

export const renameConversation = (id: string, title: string) =>
  req<ConversationSummary>(`/api/conversations/${encodeURIComponent(id)}`, json("PATCH", { title }));

export async function deleteConversation(id: string): Promise<void> {
  const r = await authFetch(`/api/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!r.ok && r.status !== 204) throw await readError(r);
}

export type { ApiError, QADone };
