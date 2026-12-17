'use strict';

const { readFile } = require('node:fs/promises');
const { join } = require('node:path');
const { version } = require('hexo-theme-next/package.json');

const { createHash } = require('node:crypto');
const { readFileSync } = require('node:fs');
const digest = createHash('sha256');
for (const file of ['_config.next.yml', 'source/_data/styles.styl', 'source/icons/icons.css',
  'plugins/hexo-translation-switch/lib/switch.js']) {
  digest.update(readFileSync(join(hexo.base_dir, file)));
}
const revision = version + '-' + digest.digest('hex').slice(0, 10);

// Keep locally served assets in sync with the theme after upgrades.
hexo.extend.filter.register('after_render:html', html =>
  html.replace(/(href="\/css\/main\.css|src="\/js\/[\w./-]+\.js)"/g, `$1?v=${revision}"`));

hexo.extend.generator.register('baidu_urls', ({ posts }) => {
  const { count, path } = hexo.config.baidu_url_submit;
  return {
    path,
    data: posts.sort('date', -1).limit(count).map(post => post.permalink).join('\n')
  };
});

hexo.extend.generator.register('baidusitemap', ({ posts }) => {
  const urls = posts.toArray()
    .filter(post => post.baidusitemap !== false && post.sitemap !== false)
    .sort((a, b) => b.updated - a.updated)
    .map(post => {
      const loc = new URL(post.permalink).href.replaceAll('&', '&amp;');
      return `  <url><loc>${loc}</loc><lastmod>${post.updated.format('YYYY-MM-DD')}</lastmod></url>`;
    });
  return {
    path: hexo.config.baidusitemap.path,
    data: ['<?xml version="1.0" encoding="UTF-8"?>',
      '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
      ...urls, '</urlset>', ''].join('\n')
  };
});

// The public site only updates after the server pulls master. Submit separately.
hexo.extend.console.register('url-submit', 'Submit URLs after the server pulls master', async () => {
  const token = process.env.BAIDU_PUSH_TOKEN;
  if (!token) {
    throw new Error('Set BAIDU_PUSH_TOKEN for manual submission. No token is required for sitemaps.');
  }
  const { host, path } = hexo.config.baidu_url_submit;
  const body = await readFile(join(hexo.public_dir, path), 'utf8');
  const query = new URLSearchParams({ site: host, token });
  const response = await fetch(`https://data.zz.baidu.com/urls?${query}`, {
    method: 'POST', body, redirect: 'error', signal: AbortSignal.timeout(15000)
  }).catch(error => {
    throw new Error(`Baidu HTTPS request failed (${error.cause?.code || error.name}). No HTTP fallback.`);
  });
  if (!response.ok) throw new Error(`Baidu HTTP ${response.status}`);
  const result = await response.json();
  if (result.error || !result.success) throw new Error('Baidu rejected submission');
  hexo.log.info(`Submitted ${result.success} URLs to Baidu`);
});

// Optimize the final HTML so excerpts and full posts follow the same rules.
const covers = require('../lib/covers.json');
// Feed readers do not use the theme's responsive HTML. Give them a small absolute URL.
hexo.extend.filter.register('after_post_render', post => {
  if (!post.excerpt || post.intro) return post;
  post.intro = post.excerpt.replace(/<img\b[^>]*>/gi, tag => {
    const url = tag.match(/\ssrc="([^"]+)"/)?.[1];
    if (!Object.hasOwn(covers, url)) return tag;
    const { id, width } = covers[url];
    return tag.replace(url, hexo.config.url + '/img/covers/' + id + '-' + (width > 640 ? 480 : width) + '.webp');
  });
  return post;
}, 30);

hexo.extend.filter.register('after_render:html', html => {
  if (!html.includes('class="next-config"')) return html;
  html = html
    .replace('<link rel="canonical" href="https://thinkwee.top/404">', '')
    .replace(/<link rel="stylesheet" href="https:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/font-awesome\/[^>]+>/,
      `<link rel="stylesheet" href="/icons/icons.css?v=${revision}">`)
    .replace('<main class="main">', '<a class="skip-content" href="#main-content">Skip to content</a><main class="main">')
    .replace('<div class="main-inner ', '<div id="main-content" tabindex="-1" class="main-inner ')
    .replace('</body>', `<script>
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('div[role="button"], a[role="button"]:not([href])').forEach(control => {
    control.tabIndex = 0;
    control.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        control.click();
      }
    });
  });
});
</script></body>`);
  if (!html.includes('class="math ') && !html.includes('$$')) {
    html = html.replace(/<script [^>]*data-name="(?:enableMath|mathjax)"[^>]*>.*?<\/script>/g, '')
      .replace(/<script src="\/js\/third-party\/math\/mathjax\.js[^"]*" defer><\/script>/g, '');
  }
  if (!html.includes('a2a_kit')) {
    html = html.replace(/<script src="\/js\/third-party\/addtoany\.js[^"]*" defer><\/script>/g, '');
  }
  if (!html.includes('id="busuanzi_value_')) {
    html = html.replace(/<script async src="https:\/\/busuanzi\.ibruce\.info\/[^"]+"><\/script>/g, '');
  }

  let first = true;
  return html.replace(/<img\b[^>]*>/gi, tag => {
    const url = tag.match(/\ssrc="([^"]+)"/)?.[1];
    if (!url) return tag;
    const cover = Object.hasOwn(covers, url) && covers[url];
    if (cover) {
      const { id, width, height } = cover;
      const base = '/img/covers/' + id;
      const display = Number(tag.match(/\swidth="(\d+)"/)?.[1]) || width;
      const full = base + '-' + width + '.webp';
      const responsive = width > 640
        ? ` srcset="${base}-480.webp 480w, ${full} ${width}w" sizes="(max-width: ${display}px) 100vw, ${display}px"` : '';
      tag = tag.replace(`src="${url}"`, `src="${full}"${responsive} data-zoom-src="${url}"`);
      if (!/\sheight=/.test(tag)) {
        tag = tag.replace('<img', `<img height="${Math.round(display * height / width)}"`);
      }
    }
    if (/\sloading=/.test(tag)) return tag;
    const eager = first && (cover || url === '/img/about_hero.webp');
    first = false;
    return tag.replace('<img', eager ? '<img fetchpriority="high"' : '<img loading="lazy" decoding="async"');
  });
}, 20);
