'use strict';

const { readFileSync } = require('node:fs');
const { join } = require('node:path');

hexo.extend.generator.register('language-switch', () => ({
  path: 'js/language-switch.js',
  data: readFileSync(join(__dirname, 'lib/switch.js'), 'utf8')
}));

hexo.extend.tag.register('language_switch', () =>
  '<button id="langToggle" type="button" aria-controls="en-content zh-content">切换中文</button>' +
  '<script defer src="/js/language-switch.js"></script>');

hexo.extend.tag.register('lang_content', ([lang], content) => {
  if (!['en', 'zh'].includes(lang)) throw new Error('Expected lang_content en or zh');
  const html = hexo.render.renderSync({ text: content, engine: 'markdown' });
  return `<div id="${lang}-content" class="lang-content" lang="${lang}">${html}</div>`;
}, { ends: true });
