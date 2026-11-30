import { create } from "zustand";

export interface ChatMessage {
  role: "user" | "assistant";
  text: string;
}

export interface ChatState {
  messages: ChatMessage[];
  streamingText: string;
  addMessage: (message: ChatMessage) => void;
  setStreamingText: (text: string) => void;
  resetChat: () => void;
}

export const useChatStore = create<ChatState>((set) => ({
  messages: [],
  streamingText: "",
  addMessage(message) {
    set((state) => ({ messages: [...state.messages, message] }));
  },
  setStreamingText(streamingText) {
    set({ streamingText });
  },
  resetChat() {
    set({ messages: [], streamingText: "" });
  },
}));
