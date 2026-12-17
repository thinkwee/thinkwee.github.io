'use strict';

const { readFile } = require('node:fs/promises');
const { join } = require('node:path');
const { version } = require('hexo-theme-next/package.json');

// Keep locally served assets in sync with the theme after upgrades.
hexo.extend.filter.register('after_render:html', html =>
  html.replace(/(href="\/css\/main\.css|src="\/js\/[\w./-]+\.js)"/g, `$1?v=${version}"`));

hexo.extend.generator.register('baidu_urls', ({ posts }) => {
  const { count, path } = hexo.config.baidu_url_submit;
  return {
    path,
    data: posts.sort('date', -1).limit(count).map(post => post.permalink).join('\n')
  };
});

hexo.extend.deployer.register('baidu_url_submitter', async () => {
  const token = process.env.BAIDU_PUSH_TOKEN;
  if (!token) {
    hexo.log.info('Skipping Baidu submission (BAIDU_PUSH_TOKEN is unset)');
    return;
  }
  const { host, path } = hexo.config.baidu_url_submit;
  const body = await readFile(join(hexo.public_dir, path), 'utf8');
  const query = new URLSearchParams({ site: host, token });
  const response = await fetch(`https://data.zz.baidu.com/urls?${query}`, {
    method: 'POST', body, redirect: 'error', signal: AbortSignal.timeout(15000)
  });
  if (!response.ok) throw new Error(`Baidu HTTP ${response.status}`);
  const result = await response.json();
  if (result.error || !result.success) throw new Error('Baidu rejected submission');
  hexo.log.info(`Submitted ${result.success} URLs to Baidu`);
});

// Pandoc emits regular img tags. Respect explicitly eager images.
hexo.extend.filter.register('after_post_render', post => {
  post.content = post.content.replace(/<img\b(?![^>]*\bloading\s*=)/gi, '<img loading="lazy"');
  return post;
});
