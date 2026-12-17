# Thinkwee's Blog

源码在 `hexo` 分支。使用 Node.js 24.15+（24 系列）、npm 和 Pandoc。Node.js 22.22.2 以上的 22 系列也可用。

```sh
npm ci
npm test
npm run server
```

`npm test` 清理 Hexo 缓存和 public，重新生成站点，检查搜索索引、站点地图、验证文件、主题资源及双语文章目录。开发时用 `npm run build` 增量构建。

## 维护

- Hexo 配置在 `_config.yml`。NexT 由 npm 安装，定制项在 `_config.next.yml` 和 `source/_data/styles.styl`。本地主题资源版本由 `scripts/site.js` 添加。
- 双语插件在 `plugins/hexo-translation-switch`。摘要后插入一次 `{% language_switch %}`，再分别用 `{% lang_content en %}` 和 `{% lang_content zh %}` 开始两段正文，每段以 `{% endlang_content %}` 结束。
- 升级依赖后运行 `npm test`。Stylus 和 glob 使用 npm overrides，升级 hexo-renderer-stylus 时检查是否仍需保留。
- 在 hexo 分支运行 `hexo b`（即 `hexo backup`）会暂存并提交所有未被 Git 忽略的源码变更，包括新增和删除的文件。用 `hexo b --dry-run` 预览。最后用 `git push` 推送源码。

## 发布

推送到 hexo 或向其发起 PR 会运行测试。选择与仓库 Pages 设置一致的发布方式。

- 分支发布沿用 `hexo clean && hexo g && hexo d && hexo b && git push`。Git 部署插件会强制更新 master，执行前确认远端和分支。仅在本地部署进程设置了 `BAIDU_PUSH_TOKEN` 时才会向百度推送最近 50 个 URL。不要将令牌写入仓库。
- 若 Pages 来源为 GitHub Actions，可在 hexo 分支手动运行 Validate Hexo and publish Pages。工作流仅上传 public 目录，不执行百度推送。
