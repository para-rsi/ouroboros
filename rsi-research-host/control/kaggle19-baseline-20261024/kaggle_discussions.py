"""Read competition topics and comments via Kaggle's installed official SDK."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urljoin, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
SORTS = {'score': 'hot', 'votes': 'top', 'updated': 'recent',
         'hot': 'hot', 'top': 'top', 'new': 'new', 'recent': 'recent', 'active': 'active'}


def topic_identity(url):
    parsed = urlparse(urljoin('https://www.kaggle.com', url))
    match = re.fullmatch(r'/(?:competitions|c)/([\w-]+)/discussion/(\d+)/?', parsed.path)
    if parsed.hostname != 'www.kaggle.com' or not match:
        raise ValueError('Expected a canonical competition discussion URL')
    return match.group(1), match.group(2)


def read_list(api, slug, sort='updated', page=1, limit=30):
    if not re.fullmatch(r'[\w-]+', slug) or sort not in SORTS:
        raise ValueError('Use a competition slug and supported discussion sort')
    result = api.competition_list_topics(slug, sort_by=SORTS[sort], page=page)
    topics = []
    for topic in result.topics:
        owner, tid = topic_identity(topic.topic_url)
        if owner != slug or tid != str(topic.id):
            raise ValueError('Discussion result belongs to another competition')
        topics.append({'topic_id': tid, 'title': topic.title,
                       'url': urljoin('https://www.kaggle.com', topic.topic_url),
                       'votes': topic.votes, 'comment_count': topic.comment_count,
                       'updated_at': str(topic.last_comment_post_date or topic.post_date)})
    if page == 1 and result.total_count > 0 and not topics:
        raise ValueError('Nonempty forum returned no topics; retry the read')
    return {'status': 'ok', 'source': 'official_sdk', 'competition': slug,
            'url': f'https://www.kaggle.com/competitions/{slug}/discussion',
            'topics': topics[:limit], 'total_count': result.total_count,
            'page': page, 'sort': SORTS[sort], 'page_count': len(topics),
            'truncated': len(topics) > limit,
            'empty_confirmed': result.total_count == 0}


def comment_row(comment):
    return {'id': comment.id, 'author': comment.author_name,
            'posted_at': str(comment.post_date), 'content': comment.content,
            'replies': [comment_row(x) for x in (comment.replies or [])]}


def read_topic(api, url, offset=0, max_chars=60000):
    offset = max(0, int(offset or 0))
    max_chars = max(1, min(200000, int(max_chars or 60000)))
    slug, tid = topic_identity(url)
    topic, comments, token = api.forums_topic_show(int(tid), page_size=100)
    if topic_identity(topic.url) != (slug, tid):
        raise ValueError('Requested topic belongs to another competition; use its canonical URL')
    if not (topic.content or '').strip():
        raise ValueError('Topic body is empty; this is not a successful read')
    pages = 1
    while token and pages < 4:
        _, more, token = api.forums_topic_show(int(tid), page_size=100, page_token=token)
        comments += more
        pages += 1
    rows = [comment_row(x) for x in comments]
    def render(row):
        return '\n\n'.join([row['author'] + ':\n' + row['content']] +
                            [render(x) for x in row['replies']])
    text = topic.title + '\n\n' + topic.content + '\n\nComments\n\n' + '\n\n'.join(map(render, rows))
    end_idx = min(len(text), offset + max_chars)
    return {'status': 'ok', 'source': 'official_sdk', 'url': urljoin('https://www.kaggle.com', topic.url),
            'title': topic.title, 'topic_id': tid, 'offset': offset, 'total_chars': len(text),
            'next_offset': end_idx if end_idx < len(text) else None, 'text': text[offset:end_idx],
            'body_chars': len(topic.content), 'comments_read': len(comments),
            'next_page_token': token, 'truncated': bool(token) or end_idx < len(text)}


def read_rules(api, slug, offset=0, max_chars=60000):
    offset = max(0, int(offset or 0))
    max_chars = max(1, min(200000, int(max_chars or 60000)))
    if not re.fullmatch(r'[\w-]+',slug):raise ValueError('Use a competition slug')
    pages=api.competition_list_pages(slug)
    # The SDK getter turns omitted optional publication metadata into False.
    # Only an explicitly supplied false flag excludes a page.
    selected={p.name.lower():p for p in pages if p.name.lower() in ('rules','foundational-rules')
              and getattr(p,'_is_published',getattr(p,'is_published',None)) is not False}
    if 'rules' not in selected or not selected['rules'].content.strip():
        raise ValueError('Competition-specific rules unavailable; no permission is inferred')
    text='\n\n'.join('# '+name+'\n\n'+selected[name].content for name in ('rules','foundational-rules') if name in selected)
    end_idx = min(len(text), offset + max_chars)
    return {'status':'ok','source':'official_sdk','competition':slug,
            'url':f'https://www.kaggle.com/competitions/{slug}/rules',
            'pages':list(selected),'offset':offset,'total_chars':len(text),
            'next_offset':end_idx if end_idx<len(text) else None,
            'text':text[offset:end_idx],'truncated':end_idx<len(text)}


def execute(action, target, sort='updated', page=1, limit=30, factory=None, offset=0, max_chars=60000):
    if factory is None:
        from rsi_ml.baseline_sources import host_kaggle_api
        factory = host_kaggle_api
    for attempt in range(3):
        try:
            api = factory()
            if action=='rules':return read_rules(api,target,offset=offset,max_chars=max_chars)
            return (read_list(api, target, sort, page, limit) if action == 'discussion_list'
                    else read_topic(api, target, offset=offset, max_chars=max_chars))
        except Exception as error:
            status = getattr(getattr(error, 'response', None), 'status_code', None)
            transient = (status in (408, 429, 500, 502, 503, 504) or
                         any(x in type(error).__name__ for x in ('Connection', 'Timeout', 'SSL')))
            if not transient or attempt == 2:
                return {'status': 'error', 'source': 'official_sdk',
                        'error_type': type(error).__name__, 'http_status': status,
                        'detail': str(error) if isinstance(error, ValueError) else 'Discussion read failed; do not infer an empty forum.'}
            time.sleep(2 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['discussion_list', 'discussion_read','rules'])
    parser.add_argument('target')
    parser.add_argument('--sort', default='updated', choices=list(SORTS))
    parser.add_argument('--page', type=int, default=1)
    parser.add_argument('--limit', type=int, default=30)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--max-chars', type=int, default=60000)
    args = parser.parse_args()
    # Command-local public-network route; credentials stay in the SDK store.
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        os.environ[key] = 'http://127.0.0.1:17891'
    existing_no_proxy = os.environ.get('NO_PROXY') or os.environ.get('no_proxy') or ''
    merged_no_proxy = ','.join(dict.fromkeys(
        part.strip() for part in (existing_no_proxy + ',127.0.0.1,localhost,::1,api.kaggle.com').split(',') if part.strip()
    ))
    os.environ['NO_PROXY'] = os.environ['no_proxy'] = merged_no_proxy
    with redirect_stdout(sys.stderr):
        result = execute(args.action, args.target, args.sort, args.page, args.limit,
                         offset=args.offset, max_chars=args.max_chars)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
