// Run against a local 2 fps launcher with Playwright installed.
const assert = require('node:assert/strict');
const {chromium} = require('playwright');

(async () => {
  const browser = await chromium.launch({headless: true});
  try {
    const page = await browser.newPage();
    await page.goto(process.argv[2] || 'http://127.0.0.1:1111/');
    await page.waitForSelector('#play:enabled');
    const frames = await page.locator('#timeline').evaluate(input => Number(input.max) + 1);
    assert.equal(await page.isChecked('#latest'), false, 'Show every pair by default');
    const sizes = await page.evaluate(async () => {
      const getSize = async query => (await (await fetch('/api/frame/0/raw' + query)).blob()).size;
      return [await getSize('?preview=1'), await getSize('')];
    });
    assert.ok(sizes[0] < sizes[1] / 5, 'Use a compact preview');
    await page.evaluate(() => {
      window.displayed = [];
      new MutationObserver(() => displayed.push(Number(document.querySelector('#timeline').value)))
        .observe(document.querySelector('#position'), {childList: true});
    });
    await page.click('#play');
    await page.waitForFunction(() => document.querySelector('#play').textContent === 'Play');
    assert.deepEqual(await page.evaluate(() => displayed), Array.from({length: frames}, (_, i) => i));

    await page.evaluate(() => { displayed.length = 0; });
    // Simulate a slow response long enough to miss several deadlines.
    await page.route('**/api/frame/1/raw*', async route => {
      await new Promise(resolve => setTimeout(resolve, 2300));
      await route.continue();
    });
    await page.click('#play');
    await page.waitForFunction(() => displayed.length === 1);
    await page.check('#latest');
    assert.equal(await page.textContent('#play'), 'Pause', 'Switching skip mode keeps playback running');
    await page.waitForFunction(() => displayed.length >= 3);
    const first = await page.evaluate(() => displayed.slice(0, 3));
    assert.deepEqual(first, [0, 1, 3], 'Skip at most one adjacent pair after a stall');
    await page.click('#play');
    await page.check('#lossless');
    await page.waitForFunction(() => document.querySelector('#status').textContent === '');
    assert.equal(await page.evaluate(() => shown.images[0].src.startsWith('data:image/png')), true);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
