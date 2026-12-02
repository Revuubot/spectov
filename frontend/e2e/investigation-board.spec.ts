import { expect, test } from '@playwright/test';
import path from 'node:path';

const ARTIFACT_DIR =
  'C:/Users/91966/.gemini/antigravity/brain/7e226262-d6cd-4096-a452-c57812d2087d/scratch';

test.describe('CausalTwin — The Investigation Board E2E', () => {
  test('complete end-to-end investigation workflow + visual screenshots', async ({
    page,
  }) => {
    const consoleLogs: string[] = [];
    page.on('console', (msg) => {
      if (msg.text().includes('[CausalTwin /whatif]')) {
        consoleLogs.push(msg.text());
      }
    });

    await page.goto('/');

    // 1. First-run tour appears; step or skip cleanly
    const tourModal = page.getByTestId('guided-tour-modal');
    await expect(tourModal).toBeVisible();
    await page.getByTestId('tour-skip-btn').click();
    await expect(tourModal).toBeHidden();

    // Verify Floor loaded with schematic & failure dial
    await expect(page.getByTestId('screen-floor')).toBeVisible();
    await expect(page.getByTestId('plant-schematic-svg')).toBeVisible();
    const initialDialText = await page.getByTestId('failure-dial-value').textContent();
    expect(initialDialText).toContain('%');

    // Screenshot Desktop Screen 1: THE FLOOR
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, 'desktop-1-floor.png'),
      fullPage: true,
    });

    // 2. Step an actionable detent knob & confirm Failure Dial + /whatif latency update
    await page.getByTestId('knob-inc-coolant_valve_pct').click();
    await page.getByTestId('knob-inc-coolant_valve_pct').click();
    await expect(page.getByTestId('header-whatif-latency')).toBeVisible();
    const updatedDialText = await page.getByTestId('failure-dial-value').textContent();
    expect(updatedDialText).not.toBe('');
    expect(consoleLogs.length).toBeGreaterThan(0);
    console.log('MEASURED_WHATIF_LOGS:', consoleLogs.join(' | '));

    // 3. Sensor Sabotage on The Floor: inject noise or kill a sensor and verify before/after
    await page.getByTestId('sabotage-kill-chuck_temp_c').click();
    await expect(page.getByTestId('sabotage-before-after')).toBeVisible({
      timeout: 20_000,
    });
    await page.getByTestId('sabotage-restore-btn').click();
    await expect(page.getByTestId('sabotage-before-after')).toBeHidden({
      timeout: 15_000,
    });

    // 4. Switch to Screen 2: THE BOARD
    await page.getByTestId('folder-tab-board').click();
    await expect(page.getByTestId('screen-board')).toBeVisible();

    // Flip the "???" hidden/exogenous confounder card (3D flip)
    const confCard = page.getByTestId('confounder-card-ambient_fab_load');
    await expect(confCard).toHaveAttribute('data-flipped', 'false');
    await confCard.click();
    await expect(confCard).toHaveAttribute('data-flipped', 'true');

    // Toggle "Peel back to truth" overlay
    await page.getByTestId('peel-truth-toggle').click();
    await expect(page.getByTestId('truth-overlay-legend')).toBeVisible();

    // Screenshot Desktop Screen 2: THE BOARD
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, 'desktop-2-board.png'),
      fullPage: true,
    });

    // Scrub across the regime change
    const scrubber = page.getByTestId('regime-scrubber-input');
    await scrubber.fill('55');
    await scrubber.dispatchEvent('change');
    await expect(page.getByTestId('regime-scrubber-bar')).toContainText('REGIME');

    // 5. Switch to Screen 3: SCOREBOARD, run Pick Your Fix, and download reports
    await page.getByTestId('folder-tab-scoreboard').click();
    await expect(page.getByTestId('screen-scoreboard')).toBeVisible();

    await page.getByTestId('challenge-run-btn').click();
    await expect(page.getByTestId('challenge-results-grid')).toBeVisible({
      timeout: 30_000,
    });
    await expect(page.getByTestId('challenge-tally-badge')).toContainText('ROUNDS: 1');

    // Download Markdown & JSON evaluation reports
    const mdDownloadPromise = page.waitForEvent('download');
    await page.getByTestId('download-report-md').click();
    const mdDownload = await mdDownloadPromise;
    expect(mdDownload.suggestedFilename()).toBe('BENCHMARK_REPORT.md');

    const jsonDownloadPromise = page.waitForEvent('download');
    await page.getByTestId('download-report-json').click();
    const jsonDownload = await jsonDownloadPromise;
    expect(jsonDownload.suggestedFilename()).toBe('causaltwin_evaluation_report.json');

    // Screenshot Desktop Screen 3: SCOREBOARD
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, 'desktop-3-scoreboard.png'),
      fullPage: true,
    });

    // 6. Trigger Demo Mode and confirm real-endpoint narration banner runs
    await page.getByTestId('demo-mode-btn').click();
    await expect(page.getByTestId('demo-narration-banner')).toBeVisible();
    await page.getByTestId('demo-mode-stop-btn').click();

    // 7. Capture Mobile Responsive Screenshots (390x844) across all 3 screens
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByTestId('folder-tab-floor').click();
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, 'mobile-1-floor.png'),
      fullPage: true,
    });
    await page.getByTestId('folder-tab-board').click();
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, 'mobile-2-board.png'),
      fullPage: true,
    });
    await page.getByTestId('folder-tab-scoreboard').click();
    await page.screenshot({
      path: path.join(ARTIFACT_DIR, 'mobile-3-scoreboard.png'),
      fullPage: true,
    });
  });

  test('shows themed tangled-string error UI when backend drops mid-session and recovers cleanly', async ({
    page,
  }) => {
    await page.goto('/');
    await expect(page.getByTestId('guided-tour-modal')).toBeVisible();
    await page.getByTestId('tour-skip-btn').click();
    await expect(page.getByTestId('screen-floor')).toBeVisible();

    // Simulate backend disconnection mid-session on /api/v1/simulate-do
    let blockBackend = true;
    await page.route('**/api/v1/simulate-do', async (route) => {
      if (blockBackend) {
        await route.abort('connectionrefused');
      } else {
        await route.continue();
      }
    });

    await page.getByTestId('knob-inc-coolant_valve_pct').click();
    await expect(page.getByTestId('transient-error-banner')).toContainText(
      'String is tangled. Retrying...'
    );

    // Restore backend connection and verify recovery
    blockBackend = false;
    await page.getByTestId('transient-error-banner').getByRole('button', { name: /RETRY WIRE/i }).click();
    await expect(page.getByTestId('transient-error-banner')).toBeHidden();
  });
});
