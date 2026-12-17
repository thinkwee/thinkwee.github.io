'use strict';

const { execFileSync } = require('node:child_process');
const { mkdtempSync, rmSync, statSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');

// Start from the published commit even on a fresh laptop. A concurrent push
// must be rejected, so the server can always pull a fast-forward update.
hexo.extend.deployer.register('site_git', ({ repo, branch }) => {
  if (branch !== 'master' || !repo) throw new Error('Expected a master deployment target');
  const cwd = hexo.public_dir;
  for (const path of ['index.html', 'css/main.css', 'search.xml', 'sitemap.xml']) {
    const file = statSync(join(cwd, path));
    if (!file.isFile() || !file.size) throw new Error('Missing output: ' + path);
  }
  const tmp = mkdtempSync(join(tmpdir(), 'hexo-publish-'));
  const run = (...args) => execFileSync('git', args, {
    cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit']
  }).trim();
  try {
    run('clone', '--quiet', '--depth=1', '--single-branch', '--branch', branch,
      '--no-tags', '--no-checkout', '--filter=blob:none', '--', repo, tmp);
    const git = (...args) => run('--git-dir', join(tmp, '.git'), '--work-tree', cwd, ...args);
    git('add', '-A', '--', '.');
    if (git('write-tree') === git('rev-parse', 'HEAD^{tree}')) {
      hexo.log.info('Published files are unchanged.');
      return;
    }
    git('commit', '-m', 'Site updated: ' + new Date().toISOString());
    git('push', 'origin', 'HEAD:refs/heads/master');
    hexo.log.info('Published master ' + git('rev-parse', '--short', 'HEAD'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
