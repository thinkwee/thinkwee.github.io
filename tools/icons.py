"""Build a local icon subset from an extracted @fortawesome/fontawesome-free package."""
import re
import shutil
import sys
from pathlib import Path
from fontTools import subset

package = Path(sys.argv[1])
out = Path('source/icons')
out.mkdir(exist_ok=True)
shutil.copyfile(package / 'LICENSE.txt', out / 'LICENSE.txt')
css = (package / 'css/all.min.css').read_text()
pages = '\n'.join(p.read_text() for p in Path('public').rglob('*')
                  if p.suffix in ('.js', '.html', '.css') and p.parts[1] not in ('game', 'novel', 'icons'))
names = set(re.findall(r'\bfa-[\w-]+', pages + Path('_config.next.yml').read_text()))
codes = set(int(c, 16) for c in re.findall(r'\\(f[\da-f]{3})', pages))


def select_icon(match):
    if names.intersection(re.findall(r'fa-[\w-]+', match[1])):
        codes.add(int(match[2], 16))
        return match[0]
    return ''


css = re.sub(r'([^{}]+)\{--fa:"\\([\da-f]+)"\}', select_icon, css)
assert len(codes) > 20, 'Build the site before extracting icon usage'
css = re.sub(r'@font-face\{[^}]*?fa-v4compatibility[^}]*\}', '', css)
css = css.replace('../webfonts/', './')
(out / 'icons.css').write_text(css)
for face in ['solid-900', 'regular-400', 'brands-400']:
    filename = f'fa-{face}.woff2'
    options = subset.Options()
    options.name_IDs = ['*']
    font = subset.load_font(str(package / 'webfonts' / filename), options)
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(unicodes=codes)
    subsetter.subset(font)
    # SIL OFL reserves the upstream font name. CSS aliases keep NexT compatible.
    for record in font['name'].names:
        if record.nameID in (1, 3, 4, 6, 16, 18, 21, 25):
            record.string = ('ThinkweeIcons-' + face).encode(record.getEncoding())
    font.flavor = 'woff2'
    font.save(out / filename)
