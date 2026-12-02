import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import type { ChallengeRoundRecord, ScreenId } from '../types/causaltwin';

export interface SabotageSnapshot {
  originScenarioId: string;
  variable: string;
  label: string;
  mode: 'kill' | 'noise';
  beforeStability: number;
  beforeConfidence: number;
  beforeEdgeCount: number;
  afterStability: number;
  afterConfidence: number;
  afterEdgeCount: number;
}

export interface InspectorSelection {
  kind: 'node' | 'edge';
  id: string;
}

export interface DemoBannerState {
  active: boolean;
  stepIndex: number;
  totalSteps: number;
  caption: string;
}

interface PersistedSlice {
  soundEnabled: boolean;
  tourSeen: boolean;
  challengeTally: {
    rounds: number;
    userWins: number;
    causalTwinWins: number;
    baselineWins: number;
    history: ChallengeRoundRecord[];
  };
}

interface InvestigationState extends PersistedSlice {
  activeScreen: ScreenId;
  scenarioId: string;
  activeInterventions: Record<string, number>;
  playheadIndex: number;
  isPlaying: boolean;
  peelBackTruth: boolean;
  confounderFlipped: Record<string, boolean>;
  selectedInspector: InspectorSelection | null;
  sabotage: SabotageSnapshot | null;
  lastWhatIfMs: number | null;
  whatIfHistoryMs: number[];
  tourOpen: boolean;
  shortcutsOpen: boolean;
  demoState: DemoBannerState | null;
  rippleSeq: number;

  setActiveScreen: (screen: ScreenId) => void;
  setScenarioId: (id: string) => void;
  setInterventionValue: (variable: string, value: number) => void;
  replaceInterventions: (next: Record<string, number>) => void;
  clearInterventions: () => void;
  setPlayheadIndex: (idx: number | ((prev: number) => number)) => void;
  setIsPlaying: (playing: boolean) => void;
  togglePlay: () => void;
  togglePeelBackTruth: () => void;
  setPeelBackTruth: (val: boolean) => void;
  toggleConfounderFlip: (nodeId: string) => void;
  setSelectedInspector: (sel: InspectorSelection | null) => void;
  setSabotage: (snap: SabotageSnapshot | null) => void;
  recordWhatIfLatency: (ms: number) => void;
  toggleSound: () => void;
  setTourOpen: (open: boolean) => void;
  completeTour: () => void;
  setShortcutsOpen: (open: boolean) => void;
  setDemoState: (state: DemoBannerState | null) => void;
  triggerRipple: () => void;
  recordChallengeRound: (round: ChallengeRoundRecord) => void;
  resetChallengeTally: () => void;
}

const INITIAL_TALLY = {
  rounds: 0,
  userWins: 0,
  causalTwinWins: 0,
  baselineWins: 0,
  history: [] as ChallengeRoundRecord[],
};

export const useInvestigationStore = create<InvestigationState>()(
  persist(
    (set) => ({
      activeScreen: 'floor',
      scenarioId: 'plasma-etch-chamber',
      activeInterventions: {},
      playheadIndex: 95,
      isPlaying: false,
      peelBackTruth: false,
      confounderFlipped: {},
      selectedInspector: null,
      sabotage: null,
      lastWhatIfMs: null,
      whatIfHistoryMs: [],
      soundEnabled: false, // Explicitly OFF by default per spec
      tourSeen: false,
      tourOpen: false,
      shortcutsOpen: false,
      demoState: null,
      rippleSeq: 0,
      challengeTally: INITIAL_TALLY,

      setActiveScreen: (activeScreen) => set({ activeScreen }),
      setScenarioId: (scenarioId) =>
        set({
          scenarioId,
          activeInterventions: {},
          selectedInspector: null,
          sabotage: null,
        }),
      setInterventionValue: (variable, value) =>
        set((s) => ({
          activeInterventions: { ...s.activeInterventions, [variable]: value },
          rippleSeq: s.rippleSeq + 1,
        })),
      replaceInterventions: (activeInterventions) =>
        set((s) => ({ activeInterventions, rippleSeq: s.rippleSeq + 1 })),
      clearInterventions: () =>
        set((s) => ({ activeInterventions: {}, rippleSeq: s.rippleSeq + 1 })),
      setPlayheadIndex: (updater) =>
        set((s) => ({
          playheadIndex:
            typeof updater === 'function' ? updater(s.playheadIndex) : updater,
        })),
      setIsPlaying: (isPlaying) => set({ isPlaying }),
      togglePlay: () => set((s) => ({ isPlaying: !s.isPlaying })),
      togglePeelBackTruth: () => set((s) => ({ peelBackTruth: !s.peelBackTruth })),
      setPeelBackTruth: (peelBackTruth) => set({ peelBackTruth }),
      toggleConfounderFlip: (nodeId) =>
        set((s) => ({
          confounderFlipped: {
            ...s.confounderFlipped,
            [nodeId]: !s.confounderFlipped[nodeId],
          },
        })),
      setSelectedInspector: (selectedInspector) => set({ selectedInspector }),
      setSabotage: (sabotage) => set({ sabotage }),
      recordWhatIfLatency: (ms) =>
        set((s) => ({
          lastWhatIfMs: ms,
          whatIfHistoryMs: [...s.whatIfHistoryMs.slice(-29), ms],
        })),
      toggleSound: () => set((s) => ({ soundEnabled: !s.soundEnabled })),
      setTourOpen: (tourOpen) => set({ tourOpen }),
      completeTour: () => set({ tourSeen: true, tourOpen: false }),
      setShortcutsOpen: (shortcutsOpen) => set({ shortcutsOpen }),
      setDemoState: (demoState) => set({ demoState }),
      triggerRipple: () => set((s) => ({ rippleSeq: s.rippleSeq + 1 })),
      recordChallengeRound: (round) =>
        set((s) => ({
          challengeTally: {
            rounds: s.challengeTally.rounds + 1,
            userWins: s.challengeTally.userWins + (round.winner === 'user' ? 1 : 0),
            causalTwinWins:
              s.challengeTally.causalTwinWins +
              (round.winner === 'causaltwin' || round.winner === 'tie' ? 1 : 0),
            baselineWins:
              s.challengeTally.baselineWins + (round.winner === 'baseline' ? 1 : 0),
            history: [round, ...s.challengeTally.history].slice(0, 12),
          },
        })),
      resetChallengeTally: () => set({ challengeTally: INITIAL_TALLY }),
    }),
    {
      name: 'causaltwin-investigation-board-v2',
      partialize: (state) => ({
        soundEnabled: state.soundEnabled,
        tourSeen: state.tourSeen,
        challengeTally: state.challengeTally,
      }),
    }
  )
);
