import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { RubberStamp } from '../components/primitives/RubberStamp';
import { FailureDial } from '../components/primitives/FailureDial';
import { DetentKnob } from '../components/primitives/DetentKnob';
import { getEdgeVisualSpec } from '../components/board/StringEdge';
import { TOKENS } from '../styles/tokens';

describe('Investigation Board Primitives', () => {
  it('maps RubberStamp verdicts to the exact Investigation Board palette variants', () => {
    const { rerender } = render(<RubberStamp text="CAUSAL" />);
    expect(screen.getByTestId('rubber-stamp')).toHaveAttribute('data-variant', 'cobalt');

    rerender(<RubberStamp text="CORRELATED ONLY" />);
    expect(screen.getByTestId('rubber-stamp')).toHaveAttribute('data-variant', 'brick');

    rerender(<RubberStamp text="UNRESOLVED" />);
    expect(screen.getByTestId('rubber-stamp')).toHaveAttribute('data-variant', 'mustard');
  });

  it('renders FailureDial probability, scales CI band width, and shows CANT TELL on abstain', () => {
    const { rerender } = render(
      <FailureDial probability={0.824} ci90={[0.75, 0.89]} />
    );
    expect(screen.getByTestId('failure-dial-value')).toHaveTextContent('82.4%');
    const narrowBand = Number(
      screen.getByTestId('failure-dial-ci-band').getAttribute('data-ci-width')
    );

    rerender(<FailureDial probability={0.824} ci90={[0.42, 0.96]} />);
    const wideBand = Number(
      screen.getByTestId('failure-dial-ci-band').getAttribute('data-ci-width')
    );
    expect(wideBand).toBeGreaterThan(narrowBand);

    rerender(<FailureDial probability={null} abstain abstainReason="Sensor severed" />);
    expect(screen.getByTestId('failure-dial-abstain-msg')).toHaveTextContent(
      'ABSTAINED: Sensor severed'
    );
    expect(screen.queryByTestId('failure-dial-value')).not.toBeInTheDocument();
  });

  it('supports keyboard arrow keys and detent steppers on DetentKnob', () => {
    const onChange = vi.fn();
    render(
      <DetentKnob
        id="coolant_valve_pct"
        label="Coolant Valve"
        unit="%"
        value={50}
        observedValue={36}
        min={25}
        max={100}
        isClamped={true}
        onChange={onChange}
      />
    );

    const slider = screen.getByRole('slider', { name: /Coolant Valve actuator knob/i });
    fireEvent.keyDown(slider, { key: 'ArrowRight' });
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange.mock.calls[0][0]).toBeGreaterThan(50);

    fireEvent.click(screen.getByTestId('knob-dec-coolant_valve_pct'));
    expect(onChange).toHaveBeenCalledTimes(2);
    expect(onChange.mock.calls[1][0]).toBeLessThan(50);
  });

  it('differentiates StringEdge styles by color AND dash pattern across verdicts', () => {
    const causal = getEdgeVisualSpec('CAUSAL', 0.65, 0.92);
    const corr = getEdgeVisualSpec('CORRELATED ONLY', 0.85, 0.85);
    const unres = getEdgeVisualSpec('UNRESOLVED', 0.35, 0.55);

    expect(causal.stroke).toBe(TOKENS.colors.cobalt);
    expect(causal.strokeDasharray).toBeUndefined();

    expect(corr.stroke).toBe(TOKENS.colors.brick);
    expect(corr.strokeDasharray).toBe('7 5');

    expect(unres.stroke).toBe(TOKENS.colors.mustard);
    expect(unres.strokeDasharray).toBe('10 4 2 4');
    expect(causal.opacity).toBeGreaterThan(unres.opacity);
  });
});
