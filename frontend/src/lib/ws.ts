/**
 * Lightweight WebSocket client for the Copilot panel.
 *
 * The backend WS endpoint lives at <API_BASE>/ws (ws:// or wss://).
 * This module exposes a factory that opens one connection per call and
 * returns a small handle for sending events and teardown.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** Replace the http(s) scheme with ws(s). */
function toWsUrl(base: string): string {
  return base.replace(/^http/, "ws") + "/ws";
}

// ---------------------------------------------------------------------------
// Inbound event types (frontend → backend)
// ---------------------------------------------------------------------------

export interface ChatMessageEvent {
  type: "chat_message";
  content: string;
}

export interface ApplyActionEvent {
  type: "apply_action";
  action: Record<string, unknown>;
}

export interface RejectActionEvent {
  type: "reject_action";
  action: Record<string, unknown>;
}

export interface StartOptimizationEvent {
  type: "start_optimization";
}

/**
 * Partial state patch the frontend pushes whenever the user edits a curve,
 * weight, or GA parameter so the backend can stay in sync.
 */
export interface StateUpdateEvent {
  type: "state_update";
  state: Record<string, unknown>;
}

/** Frontend initiates session handshake with its currently known chat id. */
export interface SessionHelloEvent {
  type: "session_hello";
  chat_id: string | null;
}

export type WsOutbound =
  | SessionHelloEvent
  | ChatMessageEvent
  | ApplyActionEvent
  | RejectActionEvent
  | StartOptimizationEvent
  | StateUpdateEvent;

// ---------------------------------------------------------------------------
// Outbound event types (backend → frontend)
// ---------------------------------------------------------------------------

export interface TokenEvent {
  type: "token";
  text: string;
}

/** Emitted before each agent runs so the UI can show which one is active. */
export interface AgentStatusEvent {
  type: "agent_status";
  node: string;
  label: string;
}

export interface CopilotActionEvent {
  type: "copilot_action";
  action: Record<string, unknown>;
}

export interface ObjectiveUpdatedEvent {
  type: "objective_updated";
  payload: Record<string, unknown>;
}

export interface LlmResponseEvent {
  type: "llm_response";
  message: string;
  action: Record<string, unknown> | null;
}

/**
 * Full authoritative state broadcast by the backend after any mutation
 * (user edit or LLM action).  The frontend should re-render from this.
 */
export interface StateSyncedEvent {
  type: "state_synced";
  state: Record<string, unknown> | null;
}

/** Backend requests the frontend to push its full local state snapshot. */
export interface RequestStateSyncEvent {
  type: "request_state_sync";
}

/** Backend acknowledges the current chat session id. */
export interface SessionAckEvent {
  type: "session_ack";
  chat_id: string;
  resumed: boolean;
}

export interface ErrorEvent {
  type: "error";
  message: string;
}

export interface DoneEvent {
  type: "done";
}

export type WsInbound =
  | SessionAckEvent
  | AgentStatusEvent
  | TokenEvent
  | CopilotActionEvent
  | ObjectiveUpdatedEvent
  | LlmResponseEvent
  | StateSyncedEvent
  | RequestStateSyncEvent
  | ErrorEvent
  | DoneEvent;

// ---------------------------------------------------------------------------
// Connection handle
// ---------------------------------------------------------------------------

export interface CopilotWsHandle {
  /** Send a structured event to the backend. */
  send: (event: WsOutbound) => void;
  /** Tear down the WebSocket connection. */
  close: () => void;
}

export interface CopilotWsOptions {
  onMessage: (event: WsInbound) => void;
  onOpen?: () => void;
  onClose?: () => void;
  onError?: (error: Event) => void;
}

/**
 * Open a Copilot WebSocket connection and return a handle for sending events.
 *
 * The connection is created lazily on first call and the caller is responsible
 * for calling `handle.close()` on component unmount.
 */
export function createCopilotWs(options: CopilotWsOptions): CopilotWsHandle {
  const url = toWsUrl(API_BASE);
  const ws = new WebSocket(url);

  ws.onopen = () => options.onOpen?.();
  ws.onclose = () => options.onClose?.();
  ws.onerror = (err) => options.onError?.(err);
  ws.onmessage = (evt) => {
    try {
      const data = JSON.parse(evt.data as string) as WsInbound;
      options.onMessage(data);
    } catch {
      // Ignore malformed frames
    }
  };

  return {
    send(event) {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(event));
      }
    },
    close() {
      ws.close();
    },
  };
}
