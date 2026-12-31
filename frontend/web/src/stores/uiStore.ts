import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import type { TutorMode } from '../types/api';
import type {
  LightboxImageItem,
  SupportingPaneTab,
  WorkspaceView,
} from '../types/chat';

export type ThemeMode = 'light' | 'dark';

export interface UiState {
  theme: ThemeMode;
  sidebarCollapsed: boolean;
  mobileSidebarOpen: boolean;
  activeView: WorkspaceView;
  showReasoning: boolean;
  tutorMode: TutorMode;
  supportingPaneOpen: boolean;
  supportingPaneTab: SupportingPaneTab;
  inspectedMessageId: string | null;
  highlightedSourceIndex: number | null;
  settingsOpen: boolean;
  serverApiConfigured: boolean;
  editionRegion: string;
  lightboxImages: LightboxImageItem[];
  lightboxIndex: number;

  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  toggleSidebarCollapsed: () => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  setMobileSidebarOpen: (open: boolean) => void;
  setActiveView: (view: WorkspaceView) => void;
  setShowReasoning: (enabled: boolean) => void;
  toggleShowReasoning: () => void;
  setTutorMode: (mode: TutorMode) => void;
  toggleTutorMode: () => void;
  openSupportingPane: (
    messageId: string,
    tab?: SupportingPaneTab,
    highlightSourceIndex?: number | null,
  ) => void;
  setSupportingPaneTab: (tab: SupportingPaneTab) => void;
  syncInspectedMessage: (messageId: string | null) => void;
  closeSupportingPane: () => void;
  openSettings: () => void;
  closeSettings: () => void;
  setServerHealth: (info: { apiConfigured: boolean; editionRegion?: string }) => void;
  openLightbox: (images: LightboxImageItem[], startIndex?: number) => void;
  setLightboxIndex: (index: number) => void;
  closeLightbox: () => void;
}

function applyThemeToDocument(theme: ThemeMode) {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  if (theme === 'dark') {
    root.classList.add('dark');
  } else {
    root.classList.remove('dark');
  }
}

export const useUiStore = create<UiState>()(
  persist(
    (set, get) => ({
      theme: 'light',
      sidebarCollapsed: false,
      mobileSidebarOpen: false,
      activeView: 'chat',
      showReasoning: true,
      tutorMode: 'direct',
      supportingPaneOpen: false,
      supportingPaneTab: 'sources',
      inspectedMessageId: null,
      highlightedSourceIndex: null,
      settingsOpen: false,
      serverApiConfigured: true,
      editionRegion: '',
      lightboxImages: [],
      lightboxIndex: 0,

      setTheme: (theme) => {
        applyThemeToDocument(theme);
        set({ theme });
      },

      toggleTheme: () => {
        const next: ThemeMode = get().theme === 'light' ? 'dark' : 'light';
        applyThemeToDocument(next);
        set({ theme: next });
      },

      toggleSidebarCollapsed: () =>
        set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),

      setSidebarCollapsed: (collapsed) => set({ sidebarCollapsed: collapsed }),

      setMobileSidebarOpen: (open) => set({ mobileSidebarOpen: open }),

      setActiveView: (view) =>
        set({
          activeView: view,
          mobileSidebarOpen: false,
        }),

      setShowReasoning: (enabled) => set({ showReasoning: enabled }),

      toggleShowReasoning: () =>
        set((state) => ({ showReasoning: !state.showReasoning })),

      setTutorMode: (mode) => set({ tutorMode: mode }),

      toggleTutorMode: () =>
        set((state) => ({
          tutorMode: state.tutorMode === 'direct' ? 'guided' : 'direct',
        })),

      openSupportingPane: (messageId, tab = 'sources', highlightSourceIndex = null) =>
        set({
          supportingPaneOpen: true,
          inspectedMessageId: messageId,
          supportingPaneTab: tab,
          highlightedSourceIndex: highlightSourceIndex,
        }),

      setSupportingPaneTab: (tab) => set({ supportingPaneTab: tab }),

      syncInspectedMessage: (messageId) =>
        set({
          inspectedMessageId: messageId,
          highlightedSourceIndex: null,
        }),

      closeSupportingPane: () =>
        set({
          supportingPaneOpen: false,
          highlightedSourceIndex: null,
        }),

      openSettings: () =>
        set({
          settingsOpen: true,
          mobileSidebarOpen: false,
        }),

      closeSettings: () => set({ settingsOpen: false }),

      setServerHealth: ({ apiConfigured, editionRegion }) =>
        set((state) => ({
          serverApiConfigured: apiConfigured,
          editionRegion: editionRegion ?? state.editionRegion,
        })),

      openLightbox: (images, startIndex = 0) => {
        if (!images.length) return;
        const clamped = Math.max(0, Math.min(startIndex, images.length - 1));
        set({
          lightboxImages: images,
          lightboxIndex: clamped,
        });
      },

      setLightboxIndex: (index) =>
        set((state) => ({
          lightboxIndex: Math.max(
            0,
            Math.min(index, Math.max(0, state.lightboxImages.length - 1)),
          ),
        })),

      closeLightbox: () =>
        set({
          lightboxImages: [],
          lightboxIndex: 0,
        }),
    }),
    {
      name: 'kag-pro-ui',
      partialize: (state) => ({
        theme: state.theme,
        sidebarCollapsed: state.sidebarCollapsed,
        showReasoning: state.showReasoning,
        tutorMode: state.tutorMode,
      }),
      onRehydrateStorage: () => (state) => {
        if (state?.theme) {
          applyThemeToDocument(state.theme);
        }
      },
    },
  ),
);
