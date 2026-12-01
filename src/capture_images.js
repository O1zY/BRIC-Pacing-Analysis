// Renders both dashboard pages and saves each section as a 2x PNG as images.
// Usage: python -m http.server 8765 --directory docs   (in another terminal), then: node src/capture_images.js
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');

const PAGES = {
  'index.html': ['01-headline', '02-pacing-profile', '03-leader-conversion', '04-start-and-stroke-rate', '05-age-weight', '06-winning-times'],
  'predictions.html': ['07-forecast-headline', '08-forecast-racecard', '09-forecast-gb-team', '10-forecast-how-it-works', '11-forecast-model-breakdown', '12-forecast-backtest'],
};

(async () => {
  const out = path.join(__dirname, '..', 'assets', 'images');
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch();
  for (const [page, names] of Object.entries(PAGES)) {
    const tab = await browser.newPage({ viewport: { width: 1200, height: 900 }, deviceScaleFactor: 2, colorScheme: 'light' });
    await tab.goto(`http://localhost:8765/${page}`);
    await tab.waitForTimeout(1500);
    const bands = await tab.$$('header.band, main section.band:not([hidden])');
    for (let i = 0; i < names.length && i < bands.length; i++) {
      await bands[i].screenshot({ path: path.join(out, names[i] + '.png') });
    }
    await tab.close();
  }
  await browser.close();
})();
