# Writes feed.xml from episodes/episodes.json and the MP3s in episodes/.
# python3 tools/build_feed.py   (run from the repo root)
import json, os, subprocess, html
from email.utils import format_datetime
from datetime import datetime
BASE = 'https://ot-11.github.io/fusion-podcast/'
eps = json.load(open('episodes/episodes.json'))
def dur(p):
    s = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p]))
    return f'{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}'
items = []
for e in sorted(eps, key=lambda e: e['n'], reverse=True):
    mp3 = f"episodes/{e['slug']}" + (f"-v{e['rev']}" if e.get('rev', 1) > 1 else '') + '.mp3'
    desc = e['summary'] + '\n\nSources:\n' + '\n'.join(e.get('sources', []))
    pub = format_datetime(datetime.fromisoformat(e['date'].replace('Z', '+00:00')))
    items.append(f"""    <item>
      <title>{html.escape(e['title'])}</title>
      <description>{html.escape(desc)}</description>
      <itunes:summary>{html.escape(desc)}</itunes:summary>
      <itunes:episode>{int(e['n'])}</itunes:episode>
      <itunes:episodeType>{e.get('type', 'full')}</itunes:episodeType>
      <guid isPermaLink="false">fusion-{e["slug"]}-{e.get("rev",1)}</guid>
      <pubDate>{pub}</pubDate>
      <enclosure url="{BASE}{mp3}" length="{os.path.getsize(mp3)}" type="audio/mpeg"/>
      <itunes:duration>{dur(mp3)}</itunes:duration>
      <itunes:explicit>false</itunes:explicit>
    </item>""")
feed = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Fusion: CT x Molecular Imaging</title>
    <link>{BASE}</link>
    <atom:link href="{BASE}feed.xml" rel="self" type="application/rss+xml"/>
    <language>en-ca</language>
    <description>A private learning show. A host, a physicist, a clinician and a steelman debater argue their way through CT, PET and SPECT, and how they fuse into one machine. Drama in the framing, exact facts in the content.</description>
    <itunes:author>Fusion</itunes:author>
    <itunes:image href="{BASE}cover.jpg"/>
    <itunes:category text="Science"/>
    <itunes:explicit>false</itunes:explicit>
    <itunes:type>episodic</itunes:type>
    <itunes:block>Yes</itunes:block>
{chr(10).join(items)}
  </channel>
</rss>
"""
open('feed.xml', 'w').write(feed)
print('feed.xml with', len(items), 'episodes')
