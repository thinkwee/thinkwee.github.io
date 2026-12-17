'use strict';

(() => {
  const button = document.getElementById('langToggle');
  const en = document.getElementById('en-content');
  const zh = document.getElementById('zh-content');
  if (!button || !en || !zh) return;

  const toc = document.querySelector('.post-toc:not(.placeholder-toc)');
  const headings = 'h1,h2,h3,h4,h5,h6';

  // Pandoc renders each language independently, so identical headings can share IDs.
  for (const content of [en, zh]) {
    for (const heading of content.querySelectorAll(headings)) {
      if (!heading.id || document.getElementById(heading.id) === heading) continue;
      const old = heading.id;
      do {
        heading.id = content.lang + '-' + heading.id;
      } while (document.getElementById(heading.id) !== heading);
      for (const link of content.querySelectorAll('a[href^="#"]')) {
        if (link.hash === '#' + encodeURI(old)) link.hash = heading.id;
      }
    }
  }

  function renderToc(content) {
    const root = document.createElement('ol');
    root.className = 'nav';
    const stack = [{ level: 0, list: root, count: 0 }];
    for (const heading of content.querySelectorAll(headings)) {
      if (!heading.id) continue;
      const level = Number(heading.tagName[1]);
      while (stack.at(-1).level >= level) stack.pop();
      const parent = stack.at(-1);
      if (!parent.list) {
        parent.list = document.createElement('ol');
        parent.list.className = 'nav-child';
        parent.item.append(parent.list);
      }
      parent.count++;
      const item = document.createElement('li');
      item.className = 'nav-item nav-level-' + level;
      const link = document.createElement('a');
      link.className = 'nav-link';
      link.href = '#' + heading.id;
      link.textContent = stack.map(entry => entry.count).join('.') + '. ' + heading.textContent;
      item.append(link);
      parent.list.append(item);
      stack.push({ level, item, count: 0 });
    }
    toc.replaceChildren(root);
  }

  function show(chinese) {
    en.hidden = chinese;
    zh.hidden = !chinese;
    button.textContent = chinese ? 'Switch to English' : '切换中文';
    if (toc) renderToc(chinese ? zh : en);
  }

  // NexT registers the initial links on DOMContentLoaded.
  let anchor;
  try { anchor = document.getElementById(decodeURIComponent(location.hash.slice(1))); }
  catch { /* Ignore malformed URL fragments. */ }
  show(zh.contains(anchor || null));
  button.addEventListener('click', () => {
    show(!en.hidden);
    if (toc) window.NexT?.utils?.registerSidebarTOC();
  });
})();
