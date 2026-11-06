#!/usr/bin/env python3
"""Read-only Kaggle leaderboard/discussion access through the host web session.

Run with the Playwright environment (``tools/pwenv/bin/python``). The cookie is
read from ``~/.config/kaggle-web/session`` and never printed. This is a host-side
tool; sandboxed agents call it through the MCP search worker.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

COOKIE = Path(os.path.expanduser('~/.config/kaggle-web/session'))
CHROME = os.environ.get('KAGGLE_READ_CHROMIUM')


def cookies_for_playwright():
    raw = json.loads(COOKIE.read_text())['cookies']
    return [{'name': x['name'], 'value': x['value'], 'domain': x['domain'],
             'path': x['path'], 'secure': x.get('secure', True),
             'httpOnly': x.get('http_only', False),
             'expires': x['expires'] if isinstance(x.get('expires'), int) else -1}
            for x in raw]


def open_page(url, scroll=True):
    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    executable = CHROME
    if executable is None and Path(pw.chromium.executable_path).is_file():
        executable = pw.chromium.executable_path
    proxy = os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY')
    browser = pw.chromium.launch(headless=True, executable_path=executable,
                                 **({'proxy': {'server': proxy}} if proxy else {}),
                                 args=['--no-sandbox', '--disable-dev-shm-usage'])
    ctx = browser.new_context(viewport={'width': 1400, 'height': 1200})
    ctx.add_cookies(cookies_for_playwright())
    page = ctx.new_page()
    last = None
    for attempt in range(3):
        try:
            page.goto(url, wait_until='domcontentloaded', timeout=90000)
            last = None
            break
        except Exception as error:
            last = error
            page.wait_for_timeout(3000)
    if last is not None:
        browser.close(); pw.stop()
        raise last
    page.wait_for_timeout(5000)
    try:
        if page.locator('text=OK, Got it.').count():
            page.locator('text=OK, Got it.').first.click(timeout=2000)
    except Exception:
        pass
    page.wait_for_timeout(4000)
    # A successful navigation may still leave an empty/error SPA shell. One
    # bounded reload repairs that transport failure without claiming no data.
    body = page.inner_text('body')
    if not body.strip() or 'Failed to fetch' in body:
        page.reload(wait_until='domcontentloaded', timeout=45000)
        page.wait_for_timeout(6000)
    if scroll:
        page.mouse.wheel(0, 2500)
        page.wait_for_timeout(4000)
    return pw, browser, page


def leaderboard(slug, limit=30):
    url = f'https://www.kaggle.com/competitions/{slug}/leaderboard'
    pw, browser, page = open_page(url)
    try:
        text = page.inner_text('body')
        rows = []
        cells_rows = page.eval_on_selector_all(
            'li.MuiListItem-root',
            '''els => els.map(li => {
                const d = li.querySelector(':scope > div');
                return d ? Array.from(d.children).filter(e => e.tagName === 'SPAN')
                    .map(e => (e.innerText || '').trim()) : [];
            })''')
        for cells in cells_rows:
            if len(cells) < 6:
                continue
            rank, team, score = cells[0], cells[1], cells[3]
            if not re.fullmatch(r'\d+', rank):
                continue
            if not re.fullmatch(r'-?\d+(?:\.\d+)?', score or ''):
                continue
            rows.append({'rank': int(rank), 'team': team, 'score': float(score)})
            if len(rows) >= limit:
                break
        if not rows:
            lines = [x.strip() for x in text.splitlines() if x.strip()]
            for i, line in enumerate(lines[:-2]):
                if not re.fullmatch(r'\d+', line):
                    continue
                team, score = lines[i + 1], lines[i + 2]
                if team.lower() in ('team', 'members', 'score', 'entries', 'last', 'join'):
                    continue
                if re.fullmatch(r'-?\d+(?:\.\d+)?', score):
                    rows.append({'rank': int(line), 'team': team, 'score': float(score)})
                if len(rows) >= limit:
                    break
        # A research query requests public standings, not the account's
        # personalized submission panel or browsing history. Own MID feedback
        # is released separately to the corresponding workspace.
        return {'status': 'ok', 'url': url, 'rows': rows}
    finally:
        browser.close(); pw.stop()


def _discussion_api(action, target, sort='updated', page=1, limit=30):
    # Existing workers invoke this file per request, so the correction takes
    # effect without interrupting their in-flight training/download handlers.
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run([os.environ.get('RSI_KAGGLE_CODE_PYTHON', sys.executable),
                           str(Path(__file__).with_name('kaggle_discussions.py')),
                           action, target, '--sort', sort, '--page', str(page), '--limit', str(limit)],
                          capture_output=True, text=True, timeout=240)
    if proc.stdout.strip():
        return json.loads(proc.stdout)
    return {'status': 'error', 'error_type': 'DiscussionReaderFailed',
            'detail': 'No SDK response; do not infer an empty forum.'}


def discussion_list(slug, sort='updated', page=1, limit=30):
    return _discussion_api('discussion_list', slug, sort, page, limit)


def discussion_read(url):
    return _discussion_api('discussion_read', url)


def code_list(slug, sort='score', page=1, limit=30, direction=None):
    """List public notebooks with score, votes and update time.

    The cards are client-rendered list items without a direct href on the title;
    the comments link carries the canonical ref. Score is always a badge here,
    not evidence that this code version produced it.
    """
    if direction is None:
        registry = Path(__file__).with_name('BASELINE_REGISTRY.json')
        if registry.exists():
            direction = json.loads(registry.read_text()).get('competitions', {}).get(slug, {}).get('site_direction')
    if sort == 'score' and direction not in ('higher', 'lower'):
        raise ValueError('Verified metric direction required for score ordering')
    sort_map = {'score': 'scoreAscending' if direction == 'lower' else 'scoreDescending',
                'updated': 'dateRun', 'votes': 'voteCount'}
    url = f'https://www.kaggle.com/competitions/{slug}/code?sortBy={sort_map.get(sort, "scoreDescending")}'
    page, limit = int(page), int(limit)
    if page < 1 or not 1 <= limit <= 100: raise ValueError('Use a positive page and limit 1..100')
    # The web list loads via scrolling; a page query alone can repeat page one.
    wanted = page * limit
    pw, browser, page_obj = open_page(url, scroll=False)
    try:
        rows = []
        seen = set()
        stalled = 0
        for _ in range(8):
            before = len(seen)
            cards = page_obj.eval_on_selector_all(
                'li.MuiListItem-root',
                '''els => els.map(li => {
                    const title = (li.getAttribute('aria-label') || '').replace(/ List Item$/, '');
                    const comments = li.querySelector('a[href*="/code/"][href$="/comments"]');
                    const text = li.innerText || '';
                    const score = (text.match(/Score:\\s*([-\\d.]+)/) || [])[1] || null;
                    const updated = li.querySelector('span[title]');
                    const votes = li.querySelector('[aria-label$="votes"]');
                    return {
                        title,
                        href: comments ? comments.getAttribute('href') : null,
                        score,
                        updated_title: updated ? updated.getAttribute('title') : null,
                        votes: votes ? votes.getAttribute('aria-label') : null,
                        text: text.slice(0, 500)
                    };
                })''')
            for card in cards:
                href = card.get('href') or ''
                m = re.search(r'/code/([\w-]+/[\w-]+)/comments', href)
                if not m:
                    continue
                ref = m.group(1)
                if ref in seen:
                    continue
                seen.add(ref)
                score = card.get('score')
                votes = card.get('votes') or ''
                vm = re.search(r'(\d+)', votes)
                rows.append({
                    'ref': ref,
                    'title': (card.get('title') or ref)[:200],
                    'url': f'https://www.kaggle.com/code/{ref}',
                    'public_score': float(score) if score and re.fullmatch(r'-?\d+(?:\.\d+)?', score) else None,
                    'score_role': 'badge_only',
                    'version_binding': 'unverified',
                    'votes': int(vm.group(1)) if vm else None,
                    'updated_at': card.get('updated_title'),
                    'gpu_hint': 'gpu' in ((card.get('title') or '') + ' ' + (card.get('text') or '')).lower(),
                })
            if len(rows) >= wanted:
                break
            stalled = stalled + 1 if len(seen) == before else 0
            if stalled >= 2: break
            page_obj.mouse.wheel(0, 4000)
            page_obj.wait_for_timeout(1800)
        if sort == 'updated':
            def key(row):
                value = row.get('updated_at') or ''
                try:
                    from datetime import datetime
                    return datetime.strptime(value.split(' (')[0], '%a %b %d %Y %H:%M:%S GMT%z').timestamp()
                except Exception:
                    return 0
            rows.sort(key=key, reverse=True)
        elif sort == 'votes':
            rows.sort(key=lambda row: row.get('votes') or 0, reverse=True)
        else:
            rows.sort(key=lambda row: (row['public_score'] is None,
                (row['public_score'] if direction == 'lower' else -row['public_score'])
                if row['public_score'] is not None else 0, -(row.get('votes') or 0)))
        if not rows:
            body = page_obj.inner_text('body')
            if not any(message in body for message in ('No notebooks found', 'No results found')):
                raise ValueError('Code page did not return notebook cards or a confirmed empty state; do not infer no public solutions')
        selected = rows[(page-1)*limit:page*limit]
        return {'status': 'ok', 'url': url, 'sort': sort, 'page': page,
                'direction': direction, 'rows': selected, 'count': len(selected),
                'loaded_count': len(rows),
                'coverage': 'requested_page' if len(rows) >= wanted else 'loaded_results_only'}
    finally:
        browser.close(); pw.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['leaderboard', 'discussion_list', 'discussion_read', 'code_list'])
    p.add_argument('target')
    p.add_argument('--limit', type=int, default=30)
    p.add_argument('--sort', choices=['score', 'updated', 'votes'])
    p.add_argument('--page', type=int, default=1)
    p.add_argument('--direction', choices=['higher', 'lower'])
    a = p.parse_args()
    try:
        if a.action == 'leaderboard':
            out = leaderboard(a.target, a.limit)
        elif a.action == 'discussion_list':
            out = discussion_list(a.target, a.sort or 'updated', a.page, a.limit)
        elif a.action == 'code_list':
            out = code_list(a.target, a.sort or 'score', a.page, a.limit, a.direction)
        else:
            out = discussion_read(a.target)
    except Exception as e:
        out = {'status': 'error', 'error_type': type(e).__name__, 'error': str(e)[:500]}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out.get('status') == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
