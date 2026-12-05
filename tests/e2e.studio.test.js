import { test, expect } from '@playwright/test';
import fs from 'fs';
import path from 'path';

const videoPath = path.resolve('data/veo/community-20240720.mp4');
console.log(`Video path: ${videoPath}`);

test.describe('Football Studio E2E', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('http://127.0.0.1:8010/');
    await expect(page.locator('h1')).toContainText('Football Studio');
  });

  test('upload and analyze video', async ({ page }) => {
    // Debug: Check if file exists
    console.log(`File exists: ${fs.existsSync(videoPath)}`);

    // Upload a video file
    const fileChooserPromise = page.waitForEvent('filechooser', { timeout: 10000 });
    await page.click('button:has-text("New video")');
    const fileChooser = await fileChooserPromise;
    console.log('File chooser opened');
    await fileChooser.setFiles(videoPath);
    console.log('File selected');

    // Wait for video element to appear
    const video = page.locator('video');
    await expect(video).toBeVisible({ timeout: 15000 });

    // Verify video has duration
    const duration = await video.evaluate((v) => v.duration);
    expect(duration).toBeGreaterThan(0);
    console.log(`Video duration: ${duration} seconds`);

    // Switch to Review tab
    await page.click('button:has-text("Review")');
    await page.waitForTimeout(2000);

    // Verify radar canvas is visible
    const radarCanvas = page.locator('canvas[aria-label="Top-down tactical radar"]');
    await expect(radarCanvas).toBeVisible();

    // Test layer toggles
    const playersToggle = page.locator('label:has-text("Players") input');
    await expect(playersToggle).toBeChecked();
    
    // Toggle players off and on
    await playersToggle.click();
    await expect(playersToggle).not.toBeChecked();
    await playersToggle.click();
    await expect(playersToggle).toBeChecked();

    // Test radar zoom controls
    const zoomInBtn = page.locator('.radar-controls button:has-text("+")');
    const resetBtn = page.locator('.radar-controls button:has-text("↻")');
    
    await expect(zoomInBtn).toBeVisible();
    await expect(resetBtn).toBeVisible();
    
    await zoomInBtn.click();
    await page.waitForTimeout(500);
    await resetBtn.click();
    await page.waitForTimeout(500);

    // Test keyboard shortcuts on radar
    await radarCanvas.click();
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(500);
    await page.keyboard.press('=');
    await page.waitForTimeout(500);
    await page.keyboard.press('0');
    await page.waitForTimeout(500);

    // Test annotation save
    await page.click('button:has-text("Add annotation")');
    const typeSelect = page.locator('select[aria-label="Annotation type"]');
    await typeSelect.selectOption('mark');
    const labelInput = page.locator('input[maxlength="120"]');
    await labelInput.fill('Test mark');
    await page.click('button:has-text("Save annotation")');
    
    // Verify annotation was saved
    const cueList = page.locator('.cue-list');
    await expect(cueList).toContainText('Test mark');

    // Test Export JSON
    await page.click('button:has-text("Export JSON")');
    await page.waitForTimeout(2000);
    const downloadPromise = page.waitForEvent('download');
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toContain('.timeline.json');
  });
});
