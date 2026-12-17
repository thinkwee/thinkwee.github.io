'use strict';

const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { mkdirSync, mkdtempSync, rmSync, writeFileSync, readFileSync } = require('node:fs');
const { join } = require('node:path');
const { tmpdir } = require('node:os');
const { pathToFileURL } = require('node:url');

const root = mkdtempSync(join(tmpdir(), 'hexo-deploy-test-'));
const repo = join(root, 'remote.git');
const server = join(root, 'server');
const site = join(root, 'public');
const git = (cwd, ...args) => execFileSync('git', args, { cwd, encoding: 'utf8' }).trim();
process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = 'Test';
process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = 'test@example.org';

try {
  git(root, 'init', '--bare', '--initial-branch=master', repo);
  git(repo, 'config', 'uploadpack.allowFilter', 'true');
  git(root, 'init', '--initial-branch=master', server);
  writeFileSync(join(server, 'old.html'), 'old');
  git(server, 'add', '.');
  git(server, 'commit', '-m', 'Initial site');
  git(server, 'remote', 'add', 'origin', repo);
  git(server, 'push', '-u', 'origin', 'master');

  let deploy;
  global.hexo = {
    public_dir: site,
    log: console,
    extend: { deployer: { register(name, fn) { deploy = fn; } } }
  };
  require('../scripts/deploy.js');
  const publish = () => deploy({ repo: pathToFileURL(repo).href, branch: 'master' });
  mkdirSync(join(site, 'css'), { recursive: true });
  assert.throws(publish, /ENOENT|Missing output/);
  for (const file of ['index.html', 'css/main.css', 'search.xml', 'sitemap.xml']) {
    writeFileSync(join(site, file), 'new');
  }
  publish();
  const head = git(repo, 'rev-parse', 'master');
  publish();
  assert.equal(git(repo, 'rev-parse', 'master'), head);
  git(server, 'pull', '--ff-only');
  assert.equal(git(server, 'rev-parse', 'HEAD'), head);
  assert.equal(readFileSync(join(server, 'index.html'), 'utf8'), 'new');
  assert.throws(() => readFileSync(join(server, 'old.html')), /ENOENT/);
} finally {
  rmSync(root, { recursive: true, force: true });
}
