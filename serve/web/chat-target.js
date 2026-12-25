// Chat selection is a request target, never a model-management command.
import {api} from "./lib.js";
import {S, emit, toast} from "./state.js";
export const CM = {data: null, error: null};
let catalogFetch = 0;
export function updateChatModels(data) {
  ++catalogFetch;
  CM.data = data; CM.error = null;
}
export const canQueue = () => CM.data?.can_switch_in_place === true;
export const configId = (row) => row?.file?.replace(/\.json$/, "");
const runningFile = () => S.metrics?.engine?.config || CM.data?.running;
const runningRow = () => CM.data?.models.find((m) => m.file === runningFile());
export const targetModel = (chat = S.current) => canQueue()
  ? chat?.targetModel || configId(runningRow()) || ""
  : S.health.model;
export const targetRow = (chat = S.current) => CM.data?.models.find((m) => configId(m) === targetModel(chat));
// Health/defaults are usable only after they were fetched for this exact canonical config.
// Labels may collide, and a metrics poll can observe a swap before /health catches up.
export const residentTarget = (chat = S.current) => !canQueue() || !!(targetRow(chat)
  && targetRow(chat).file === S.metrics?.engine?.config && S.healthConfig === S.metrics.engine.config
  && S.metrics.engine.model === S.health.model && S.metrics.swap?.state !== "loading");
export const targetHealth = (chat = S.current) => residentTarget(chat) ? S.health : {
  model: targetRow(chat)?.model || targetModel(chat), max_context: targetRow(chat)?.settings?.context,
  images: targetRow(chat)?.settings?.images === true, videos: false,
  text_only: targetRow(chat)?.choices?.text_only === true,
};
export async function loadChatModels() {
  const seq = ++catalogFetch;
  try {
    const data = await api("api/models");
    if (seq !== catalogFetch) return;
    updateChatModels(data);
    if (canQueue()) {
      const {persist} = await import("./chats.js");
      for (const chat of new Set([...S.chats, S.current])) {
        if (chat && !chat.targetModel) { chat.targetModel = targetModel(chat); persist(chat); }
      }
    }
  }
  catch (e) { if (seq === catalogFetch) CM.error = e.message; }
  emit();
}
export function targetError(chat = S.current) {
  if (!canQueue()) return "";
  if (CM.error) return `Cannot verify the selected model: ${CM.error}. Open the model selector to refresh.`;
  const row = targetRow(chat);
  return !row ? "The selected model is no longer installed. Select an available model."
    : !row.ok ? row.missing || "The selected model is unavailable." : "";
}
export function selectChatModel(id, chat = S.current) {
  const row = CM.data?.models.find((m) => configId(m) === id);
  if (!canQueue() || !row?.ok) {
    toast("error", "Model not selected", row?.missing || "This model is unavailable."); return false;
  }
  chat.targetModel = id;
  emit();
  return true;
}
