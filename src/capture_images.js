// Renders the dashboard and saves each section as a 2x PNG as images.
// Usage: serve docs/ on port 8765 (python -m http.server 8765 --directory docs), then: node src/capture_images.js
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');

(async () => {
  const out = path.join(__dirname, '..', 'assets', 'images');
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 }, deviceScaleFactor: 2, colorScheme: 'light' });
  await page.goto('http://localhost:8765/index.html');
  await page.waitForTimeout(1500);
  const bands = await page.$$('header.band, main section.band');
  const names = ['01-headline', '02-pacing-profile', '03-leader-conversion', '04-start-and-stroke-rate', '05-age-weight', '06-winning-times'];
  for (let i = 0; i < names.length && i < bands.length; i++) {
    await bands[i].screenshot({ path: path.join(out, names[i] + '.png') });
  }
  await browser.close();
})();
