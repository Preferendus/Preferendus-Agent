import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface SettingsState {
  copilotWidth: number;
  denseWorkspace: boolean;
  setCopilotWidth: (width: number) => void;
  setDenseWorkspace: (denseWorkspace: boolean) => void;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      copilotWidth: 500,
      denseWorkspace: false,
      setCopilotWidth(copilotWidth) {
        set({ copilotWidth });
      },
      setDenseWorkspace(denseWorkspace) {
        set({ denseWorkspace });
      },
    }),
    { name: "pfm-ai-workspace-settings" },
  ),
);
