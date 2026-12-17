'use strict';

const assert = require('node:assert/strict');
const { globSync, readFileSync } = require('node:fs');
const { JSDOM } = require('jsdom');
const read = path => readFileSync(path, 'utf8');
const output = path => read('public/' + path);

for (const pattern of ['google*.html', 'baidu_verify*.html', 'game/index.html', 'novel/index.html']) {
  const paths = globSync(pattern, { cwd: 'source' });
  assert.ok(paths.length, pattern);
  for (const path of paths) assert.equal(output(path), read('source/' + path), path);
}

for (const name of ['search', 'sitemap', 'baidusitemap']) {
  const dom = new JSDOM(output(name + '.xml'), { contentType: 'text/xml' });
  assert.ok(dom.window.document.querySelector('entry, url'), name);
  dom.window.close();
}

const version = require('hexo-theme-next/package.json').version;
assert.ok(output('index.html').includes('/css/main.css?v=' + version));
assert.ok(output('css/main.css').includes('#langToggle'));
assert.ok(output('baidu_urls.txt').startsWith('https://thinkwee.top/'));

const script = output('js/language-switch.js');
const utils = output('js/utils.js');
let count = 0;
for (const path of globSync('public/*/*/*/*/index.html')) {
  const html = read(path);
  if (!html.includes('id="langToggle"')) continue;
  assert.ok(html.includes('/js/language-switch.js'), path);
  const { window } = new JSDOM(html, { runScripts: 'outside-only', url: 'https://thinkwee.top/' });
  const doc = window.document;
  window.NexT = {};
  window.CONFIG = { scheme: 'Gemini' };
  window.HTMLElement.prototype.scrollTo = () => {};
  window.eval(utils);
  window.eval(script);
  window.NexT.utils.registerSidebarTOC();
  for (const lang of ['en', 'zh', 'en']) {
    const visible = doc.querySelectorAll('.lang-content:not([hidden])');
    assert.equal(visible.length, 1, path);
    assert.equal(visible[0].lang, lang, path);
    for (const target of window.NexT.utils.sections) {
      assert.ok(visible[0].contains(target), path + ' #' + target?.id);
    }
    doc.getElementById('langToggle').click();
  }
  window.close();
  count++;
}

const expected = globSync('source/_posts/**/*.md').filter(path => read(path).includes('{% language_switch %}'));
assert.ok(count > 0);
assert.equal(count, expected.length);
console.log(`Verified ${count} bilingual posts, static files, indexes and theme assets.`);

const home = output('index.html');
assert.match(home, /href="\/rss.xml"/);
assert.match(home, /href="\/icons\/icons.css\?v=/);
assert.match(home, /<img fetchpriority="high"/);
assert.match(home, /<img loading="lazy"/);
assert.match(home, /srcset="\/img\/covers\//);
assert.doesNotMatch(home, /googletagmanager.com|fonts.loli.net|quicklink\.umd|mathjax\.js/);
assert.match(output('404.html'), /name="robots" content="noindex"/);
const rss = new JSDOM(output('rss.xml'), { contentType: 'text/xml' });
assert.ok(rss.window.document.querySelector('channel > item > link'));
rss.window.close();

// Exact casing matters on the Linux server, including when tests run on macOS.
const files = new Set(globSync('**/*', { cwd: 'public' }));
const urls = new JSDOM(output('sitemap.xml'), { contentType: 'text/xml' });
for (const loc of urls.window.document.querySelectorAll('loc')) {
  const path = decodeURIComponent(new URL(loc.textContent).pathname.slice(1));
  assert.ok(files.has(path) || files.has(path + 'index.html'), loc.textContent);
}
urls.window.close();
for (const { id, width } of Object.values(require('../lib/covers.json'))) {
  for (const size of width > 640 ? [480, width] : [width]) {
    assert.ok(files.has(`img/covers/${id}-${size}.webp`), id);
  }
}
for (const path of files) {
  if (!path.endsWith('.html') || /^(game|novel)\//.test(path)) continue;
  const page = output(path);
  if (page.includes('class="math ')) assert.ok(page.includes('/mathjax.js'), path);
  for (const [, asset] of page.matchAll(/(?:src|href)="\/((?:js|css|img|icons|images)\/[^"?#]+)/g)) {
    assert.ok(files.has(decodeURIComponent(asset)), path + ' → ' + asset);
  }
}
