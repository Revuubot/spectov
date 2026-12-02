import React from 'react';
import type { ScenarioSummary, ScreenId } from '../types/causaltwin';
import { useInvestigationStore } from '../store/investigationStore';
import { soundEngine } from '../audio/soundEngine';
import { RubberStamp } from './primitives/RubberStamp';

interface CaseFolderHeaderProps {
  caseRunId: string;
  scenarios: ScenarioSummary[];
  currentHazard: number | null;
  isBusy: boolean;
  onSelectScenario: (id: string) => void;
  onResetCase: () => void;
  onStartDemoMode: () => void;
  onStopDemoMode: () => void;
}

const FOLDER_TABS: Array<{ id: ScreenId; code: string; title: string }> = [
  { id: 'floor', code: '1', title: 'THE FLOOR' },
  { id: 'board', code: '2', title: 'THE BOARD' },
  { id: 'scoreboard', code: '3', title: 'SCOREBOARD' },
];

export const CaseFolderHeader: React.FC<CaseFolderHeaderProps> = ({
  caseRunId,
  scenarios,
  currentHazard,
  isBusy,
  onSelectScenario,
  onResetCase,
  onStartDemoMode,
  onStopDemoMode,
}) => {
  const {
    activeScreen,
    setActiveScreen,
    scenarioId,
    soundEnabled,
    toggleSound,
    setTourOpen,
    setShortcutsOpen,
    demoState,
    lastWhatIfMs,
  } = useInvestigationStore();

  const statusText =
    currentHazard === null
      ? 'INVESTIGATING'
      : currentHazard <= 0.2
      ? 'STABILIZED'
      : 'CASE ACTIVE';

  return (
    <header className="border-b-2 border-ink bg-paper px-4 pt-3 select-none">
      {/* Top Dossier Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="bg-ink text-card px-2.5 py-1 font-heading font-extrabold text-sm tracking-wider uppercase">
            CAUSALTWIN
          </div>
          <div
            data-testid="case-file-badge"
            className="font-mono text-xs font-bold border-2 border-ink bg-card px-2.5 py-1 shadow-hardSm"
          >
            CASE FILE No. {caseRunId}
          </div>
          <RubberStamp text={statusText} size="xs" seedId={caseRunId} />
          {lastWhatIfMs !== null && (
            <span
              data-testid="header-whatif-latency"
              className="font-mono text-[11px] font-bold bg-card border border-ink px-2 py-0.5"
            >
              /whatif: {lastWhatIfMs.toFixed(1)} ms
            </span>
          )}
        </div>

        {/* Right Utility Controls */}
        <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
          <select
            aria-label="Active plant case file"
            data-testid="header-scenario-select"
            value={scenarioId}
            disabled={isBusy}
            onChange={(e) => onSelectScenario(e.target.value)}
            className="w-full sm:w-auto max-w-full bg-card border-2 border-ink px-2.5 py-1 font-mono text-xs font-bold shadow-hardSm truncate"
          >
            {scenarios.map((s) => (
              <option key={s.scenario_id} value={s.scenario_id}>
                {s.name} [{s.domain}]
              </option>
            ))}
          </select>

          {demoState?.active ? (
            <button
              type="button"
              data-testid="demo-mode-stop-btn"
              onClick={onStopDemoMode}
              className="px-3 py-1 bg-brick text-card border-2 border-ink shadow-hardSm font-bold uppercase"
            >
              STOP DEMO ({demoState.stepIndex}/{demoState.totalSteps})
            </button>
          ) : (
            <button
              type="button"
              data-testid="demo-mode-btn"
              onClick={onStartDemoMode}
              className="px-3 py-1 bg-orange hover:bg-mustard border-2 border-ink shadow-hardSm font-bold uppercase"
            >
              DEMO MODE
            </button>
          )}

          <button
            type="button"
            data-testid="reset-case-btn"
            onClick={onResetCase}
            className="px-2.5 py-1 bg-card hover:bg-mustard border-2 border-ink shadow-hardSm font-bold uppercase"
          >
            RESET [R]
          </button>

          <button
            type="button"
            data-testid="sound-toggle-btn"
            aria-pressed={soundEnabled}
            onClick={() => {
              const next = !soundEnabled;
              toggleSound();
              if (next) soundEngine.playClick(true);
            }}
            className={`px-2.5 py-1 border-2 border-ink shadow-hardSm font-bold uppercase ${
              soundEnabled ? 'bg-mustard text-ink' : 'bg-card text-ink'
            }`}
          >
            SFX: {soundEnabled ? 'ON' : 'OFF'}
          </button>

          <button
            type="button"
            data-testid="shortcuts-open-btn"
            onClick={() => setShortcutsOpen(true)}
            className="px-2.5 py-1 bg-card hover:bg-mustard border-2 border-ink shadow-hardSm font-bold uppercase"
          >
            KEYS
          </button>

          <button
            type="button"
            data-testid="tour-open-btn"
            aria-label="Open guided tour"
            onClick={() => setTourOpen(true)}
            className="w-8 h-7 bg-card hover:bg-mustard border-2 border-ink shadow-hardSm font-bold"
          >
            ?
          </button>
        </div>
      </div>

      {/* Demo Mode Live Narration Strip */}
      {demoState?.active && (
        <div
          data-testid="demo-narration-banner"
          className="mb-3 px-3 py-2 bg-mustard border-2 border-ink shadow-hardSm font-mono text-xs flex items-center justify-between gap-2"
        >
          <span>
            <strong>
              LIVE DEMO [{demoState.stepIndex}/{demoState.totalSteps}]:
            </strong>{' '}
            {demoState.caption}
          </span>
          <span className="text-[10px] font-bold uppercase">REAL BACKEND CALLS</span>
        </div>
      )}

      {/* Manila Folder Tabs */}
      <nav aria-label="Investigation screens" className="flex items-end gap-2 -mb-[2px]">
        {FOLDER_TABS.map((tab) => {
          const isActive = activeScreen === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              data-testid={`folder-tab-${tab.id}`}
              aria-current={isActive ? 'page' : undefined}
              onClick={() => {
                soundEngine.playClick(soundEnabled);
                setActiveScreen(tab.id);
              }}
              className={`px-5 py-2 border-2 border-ink font-heading font-extrabold text-xs sm:text-sm tracking-wider uppercase transition-transform ${
                isActive
                  ? 'bg-card border-b-card translate-y-0 z-10'
                  : 'bg-mustard/60 hover:bg-mustard -translate-y-0.5'
              }`}
            >
              <span className="font-mono text-[11px] mr-1.5">[{tab.code}]</span>
              {tab.title}
            </button>
          );
        })}
      </nav>
    </header>
  );
};
