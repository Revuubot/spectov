export interface DesignTokens {
  readonly colors: {
    readonly paper: string;
    readonly card: string;
    readonly ink: string;
    readonly orange: string;
    readonly cobalt: string;
    readonly mustard: string;
    readonly brick: string;
    readonly transparent: string;
    readonly current: string;
  };
  readonly fonts: {
    readonly heading: string[];
    readonly mono: string[];
  };
  readonly shadows: {
    readonly hard: string;
    readonly hardSm: string;
    readonly hardLg: string;
    readonly none: string;
  };
}

export const TOKENS: DesignTokens;
export function injectTokenCssVariables(): void;
export function deterministicTilt(id: string, scale?: number): number;
