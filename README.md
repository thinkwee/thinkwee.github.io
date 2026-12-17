# Thinkwee's Blog

源码在 `hexo` 分支，静态文件在 `master` 分支。腾讯云服务器手动拉取 master。GitHub Actions 在推送和 PR 时执行测试，不发布网站。

## 本地开发

安装 Node.js 24.15+（24 系列）、npm、Git 和 Pandoc。也支持 Node.js 22.22.2 以上的 22 系列。

```sh
npm ci
npm test
npm run server
```

`npm run build` 增量生成。修改配置、切换分支或发布前可用 `npm test` 清理缓存并完整构建。测试覆盖双语文章、资源路径大小写、RSS、站点地图、搜索索引、验证文件，以及临时 Git 仓库里的发布和快进拉取。

## 发布

在 hexo 分支检查 `git status` 和 `hexo b --dry-run`。确认所有要提交的文件后运行 `npm run release`。它会运行测试，再依次执行 `hexo d && hexo b && git push`。也可继续使用原来的命令。

```sh
hexo clean && hexo g && hexo d && hexo b && git push
```

- `hexo d` 基于远端 master 的最新提交，将 public 作为完整快照发布。master 只放生成产物，手工放入 master 的文件在下一次发布时会被移除。推送遇到并发更新会失败，不会强推。旧的 .deploy_git 不再参与发布。
- `hexo b` 会暂存所有未忽略的新增、修改和删除，提交到本地 hexo 分支。最后的 `git push` 推送源码。
- 在腾讯云站点目录的 master 分支执行 `git pull --ff-only`。若服务器使用 Nginx，希望找不到页面时显示自定义 404，可在对应站点的 server 块中配置 `error_page 404 /404.html;`。保留原有的其他子项目路由。
- `/rss.xml` 提供最近 20 篇文章摘要。`robots.txt` 声明了两个站点地图。部署不需要百度令牌。只有百度 HTTPS 证书正常、旧令牌已轮换且服务器已拉取新内容时，才可用环境变量 `BAIDU_PUSH_TOKEN` 和 `hexo url-submit` 单独提交最近 50 个链接。不要把令牌提交到仓库。

## 维护

- 配置在 `_config.yml` 和 `_config.next.yml`。NexT 由 npm 安装。定制样式在 `source/_data/styles.styl`，资源版本和页面优化在 `scripts/site.js`。
- 双语文章在摘要后插入一次 `{% language_switch %}`，再分别用 `{% lang_content en %}` 和 `{% lang_content zh %}` 开始两段正文，每段以 `{% endlang_content %}` 结束。实现见 `plugins/hexo-translation-switch`。
- 既有封面的原始地址和本地尺寸映射在 `lib/covers.json`，WebP 在 `source/img/covers`。新文章可以直接引用本地 WebP。对未登记的图片沿用原始 URL。文章首屏封面优先加载，其余默认延迟加载。
- 图标使用 Font Awesome Free 7.3.1 的本地字体子集，许可见 `source/icons/LICENSE.txt`。新增图标后先构建网站，解包对应版本的 `@fortawesome/fontawesome-free`，在已安装 fonttools 和 brotli 的 Python 环境运行 `python3 tools/icons.py /path/to/package`，再运行 `npm test`。
- About 页仅在 thinkwee.top 加载 Firebase 并计数。GitHub 星数在滚动到对应元素时获取，缓存 24 小时。
- 升级依赖后运行 `npm test`。升级 Stylus 渲染器时检查是否仍需保留 package.json 中的 Stylus 和 glob 版本覆盖。
