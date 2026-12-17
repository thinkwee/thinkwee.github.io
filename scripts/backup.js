'use strict';

const { execFileSync } = require('node:child_process');

hexo.extend.console.register('backup', 'Commit site sources on the local hexo branch', {
  options: [
    { name: '-m, --message', desc: 'Commit message' },
    { name: '--dry-run', desc: 'Preview files without staging or committing' }
  ]
}, args => {
  const git = (...argv) => execFileSync('git', argv, {
    cwd: hexo.base_dir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit']
  }).trimEnd();

  if (git('rev-parse', '--show-prefix') || git('branch', '--show-current') !== 'hexo') {
    throw new Error('Run backup in the site repository on the hexo branch.');
  }
  if (args['dry-run'] || args.dryRun) {
    hexo.log.info(git('status', '--short') || 'No source changes.');
    return;
  }

  git('add', '-A', '--', '.');
  if (!git('diff', '--cached', '--name-only')) {
    hexo.log.info('No source changes to commit.');
    return;
  }
  const timestamp = new Date().toISOString().slice(0, 19).replace('T', ' ');
  git('commit', '-m', args.message || args.m || 'Site updated: ' + timestamp + ' UTC');
  hexo.log.info('Committed on hexo: ' + git('log', '-1', '--oneline'));
  hexo.log.info('Run git push to publish the source commit.');
});
