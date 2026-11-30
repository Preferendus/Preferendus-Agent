"use client";

import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  forwardRef,
} from "react";
import {
  createCopilotWs,
  type CopilotWsHandle,
  type WsInbound,
  type WsOutbound,
} from "@/lib/ws";
import { useChatStore } from "@/stores/chatStore";
import { useSettingsStore } from "@/stores/settingsStore";
import Image from "next/image";
import ReactMarkdown from "react-markdown";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import remarkGfm from "remark-gfm";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface CopilotPanelProps {
  open: boolean;
  onToggle: () => void;
  dock?: "side" | "bottom";
  /** Called when the backend requests an initial/full frontend state sync. */
  onStateSyncRequested?: () => void;
  onWorkspaceAction?: (action: Record<string, unknown>) => boolean;
  /**
   * Called whenever the backend emits a ``state_synced`` event (i.e. after any
   * state mutation – LLM action or user edit echoed back from the server).
  * The current PreferenceState JSON, or null before one is created, is passed
  * so the parent can render from authoritative backend state.
   */
  onStateSynced?: (state: Record<string, unknown> | null) => void;
}

/** Imperative handle exposed via ``ref`` for the parent to push state updates. */
export interface CopilotPanelHandle {
  sendStateUpdate: (state: Record<string, unknown>) => void;
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

const CopilotPanel = forwardRef<CopilotPanelHandle, CopilotPanelProps>(
  function CopilotPanel(
    {
      open,
      onToggle,
      dock = "side",
      onStateSyncRequested,
      onWorkspaceAction,
      onStateSynced,
    },
    ref,
  ) {
  const messages = useChatStore((state) => state.messages);
  const streamingText = useChatStore((state) => state.streamingText);
  const addMessage = useChatStore((state) => state.addMessage);
  const setStreamingText = useChatStore((state) => state.setStreamingText);
  const resetChat = useChatStore((state) => state.resetChat);
  const [inputValue, setInputValue] = useState("");
  const [connected, setConnected] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [activeAgentLabel, setActiveAgentLabel] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const sidebarWidth = useSettingsStore((state) => state.copilotWidth);
  const setSidebarWidth = useSettingsStore((state) => state.setCopilotWidth);
  const [dragging, setDragging] = useState(false);

  const wsRef = useRef<CopilotWsHandle | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const onStateSyncedRef = useRef(onStateSynced);
  const onStateSyncRequestedRef = useRef(onStateSyncRequested);
  const currentChatIdRef = useRef<string | null>(null);
  // Ref keeps the latest streaming text readable inside stable callbacks
  const streamingTextRef = useRef("");

  useEffect(() => {
    onStateSyncedRef.current = onStateSynced;
  }, [onStateSynced]);

  useEffect(() => {
    onStateSyncRequestedRef.current = onStateSyncRequested;
  }, [onStateSyncRequested]);

  const handleResizeStart = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    setDragging(true);
    const onMove = (mv: MouseEvent) => {
      const newWidth = Math.min(900, Math.max(280, window.innerWidth - mv.clientX));
      setSidebarWidth(newWidth);
    };
    const onUp = () => {
      setDragging(false);
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
    };
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  }, [setSidebarWidth]);

  // Expose sendStateUpdate to parent via ref
  useImperativeHandle(ref, () => ({
    sendStateUpdate(state: Record<string, unknown>) {
      wsRef.current?.send({ type: "state_update", state } as WsOutbound);
    },
  }), []);

  // Auto-scroll to latest message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingText, activeAgentLabel]);

  const resetChatPanelState = useCallback(() => {
    resetChat();
    streamingTextRef.current = "";
    setInputValue("");
    setWaiting(false);
    setActiveAgentLabel(null);
  }, [resetChat]);

  const handleWsMessage = useCallback((event: WsInbound) => {
    switch (event.type) {
      case "session_ack": {
        const previousChatId = currentChatIdRef.current;
        if (previousChatId !== null && previousChatId !== event.chat_id) {
          // Server session changed (reconnect/new backend session): restart UI chat state.
          resetChatPanelState();
        }
        currentChatIdRef.current = event.chat_id;
        break;
      }
      case "token":
        // Update the authoritative buffer synchronously for done/finalize correctness.
        streamingTextRef.current += event.text;
        setStreamingText(streamingTextRef.current);
        setActiveAgentLabel(null);
        break;
      case "agent_status":
        // Shown while the named agent works, until it streams text or hands off.
        setActiveAgentLabel(event.label);
        break;
      case "copilot_action":
        onWorkspaceAction?.(event.action);
        break;
      case "llm_response":
        break;
      case "state_synced":
        // Backend echoes its authoritative state after every mutation.
        onStateSyncedRef.current?.(event.state);
        break;
      case "request_state_sync":
        // Backend asks frontend to push its local state snapshot.
        onStateSyncRequestedRef.current?.();
        break;
      case "objective_updated":
        // Already applied to backend state and echoed as state_synced.
        break;
      case "error":
        addMessage({ role: "assistant", text: `error: ${event.message}` });
        setWaiting(false);
        setActiveAgentLabel(null);
        break;
      case "done":
        {
          const finalText = streamingTextRef.current;
          if (finalText) {
            addMessage({ role: "assistant", text: finalText });
          }
        }
        streamingTextRef.current = "";
        setStreamingText("");
        setWaiting(false);
        setActiveAgentLabel(null);
        break;
    }
  }, [addMessage, onWorkspaceAction, resetChatPanelState, setStreamingText]);

  // Open/close WebSocket whenever the panel is opened/closed
  useEffect(() => {
    if (!open) {
      wsRef.current?.close();
      wsRef.current = null;
      setConnected(false);
      return;
    }

    const handle = createCopilotWs({
      onOpen: () => {
        setConnected(true);
        handle.send({
          type: "session_hello",
          chat_id: currentChatIdRef.current,
        });
      },
      onClose: () => setConnected(false),
      onError: () => setConnected(false),
      onMessage: handleWsMessage,
    });
    wsRef.current = handle;

    return () => {
      handle.close();
      wsRef.current = null;
    };
  }, [open, handleWsMessage]);

  const handleSend = useCallback(() => {
    const text = inputValue.trim();
    if (!text || waiting || !connected) return;

    addMessage({ role: "user", text });
    setInputValue("");
    setWaiting(true);
    streamingTextRef.current = "";
    setStreamingText("");
    wsRef.current?.send({ type: "chat_message", content: text });
  }, [addMessage, inputValue, waiting, connected, setStreamingText]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    },
    [handleSend],
  );

  const handleCopyTranscript = useCallback(async () => {
    const lines = messages.map((msg) => {
      const speaker = msg.role === "user" ? "User" : "AI";
      return `${speaker}: ${msg.text}`;
    });

    if (streamingTextRef.current) {
      lines.push(`AI: ${streamingTextRef.current}`);
    }

    const transcript = lines.join("\n\n");
    if (!transcript.trim()) return;

    await navigator.clipboard.writeText(transcript);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  }, [messages]);

  return (
    <>
      {/* FAB toggle – visible only when panel is closed */}
      {!open && (
        <button
          className="copilot-fab"
          type="button"
          aria-label="Open Preferendus Agent"
          aria-expanded={false}
          onClick={onToggle}
        >
          ✦
        </button>
      )}

      {/* Sidebar */}
      <aside
        className={`copilot-sidebar copilot-sidebar-${dock}${open ? " open" : ""}${dragging ? " dragging" : ""}`}
        style={open && dock === "side" ? { width: sidebarWidth } : undefined}
        aria-label="Preferendus Agent assistant"
        aria-hidden={!open}
        aria-labelledby="copilot-title"
      >
        <div className="copilot-resize-handle" onMouseDown={handleResizeStart} />
        <div className="copilot-panel">
          <header className="copilot-header">
            <div className="copilot-title-block">
              <span className="copilot-brand-mark" aria-hidden="true"><Image src="/favicon.ico" alt="" width={24} height={24} /></span>
              <span id="copilot-title">Preferendus Agent</span>
            </div>
            <div className="copilot-header-right">
              <button
                className="copilot-copy-btn"
                type="button"
                onClick={() => {
                  void handleCopyTranscript();
                }}
                aria-label={copied ? "Transcript copied" : "Copy chat transcript"}
                title={copied ? "Copied" : "Copy transcript"}
                disabled={!messages.length && !streamingText}
              >
                <svg
                  className="copilot-copy-icon"
                  viewBox="0 0 24 24"
                  aria-hidden="true"
                >
                  <rect x="9" y="9" width="10" height="10" rx="2" />
                  <rect x="5" y="5" width="10" height="10" rx="2" />
                </svg>
              </button>
              <span
                className={`copilot-status${connected ? " copilot-status-ok" : ""}`}
                aria-label={connected ? "Connected" : "Connecting…"}
              >
                {connected ? "● Connected" : "○ Connecting…"}
              </span>
            </div>
          </header>

          {/* Message list */}
          <div className="copilot-messages" aria-live="polite" aria-atomic="false">
            {messages.length === 0 && !streamingText && (
              <div className="copilot-empty-state">
                <span className="copilot-welcome-mark" aria-hidden="true">✦</span>
                <h1>What are you working through?</h1>
                <p>Tell me about your project and the decision you’re facing.</p>
              </div>
            )}
            {messages.map((msg, i) => (
              <div
                key={i}
                className={`copilot-msg copilot-msg-${msg.role}`}
              >
                <div className="markdown">
                  <ReactMarkdown
                    remarkPlugins={[remarkMath, remarkGfm]}
                    rehypePlugins={[rehypeKatex]}
                  >
                    {msg.text}
                  </ReactMarkdown>
                </div>
              </div>
            ))}
            {streamingText && (
              <div className="copilot-msg copilot-msg-assistant copilot-msg-streaming">
                {streamingText}
                <span className="copilot-cursor" aria-hidden="true" />
              </div>
            )}
            {!streamingText && activeAgentLabel && (
              <div className="copilot-status-indicator" role="status">
                <span className="copilot-typing-dots" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </span>
                <span className="copilot-status-text">{activeAgentLabel}…</span>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Input area */}
          <div className="copilot-input-row">
            <textarea
              className="copilot-input"
              placeholder={connected ? "Start typing..." : "Connecting…"}
              value={inputValue}
              disabled={!connected}
              rows={2}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyDown={handleKeyDown}
              aria-label="Preferendus Agent input"
            />
            <button
              className="btn copilot-send-btn"
              type="button"
              disabled={!connected || waiting || !inputValue.trim()}
              onClick={handleSend}
              aria-label="Send"
            >
              {waiting ? "…" : "↑"}
            </button>
          </div>
        </div>{/* .copilot-panel */}
      </aside>
    </>
  );
});

export default CopilotPanel;

