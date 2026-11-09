#!/usr/bin/env python3
"""Non-destructive academic automations. Requires NOTION_TOKEN; no stored credentials."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from datetime import date, datetime, timedelta
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo('Asia/Seoul')
DAYS = '월화수목금토일'


class AcademicError(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AcademicError('리디렉션 파일은 직접 PDF로 첨부해주세요.')


def rt(text):
    return [{'type': 'text', 'text': {'content': str(text)[i:i+1900]}}
            for i in range(0, len(str(text)), 1900)]


def txt(text):
    return {'rich_text': rt(text)}


def title(text):
    return {'title': rt(text)}


def rel(ids):
    return {'relation': [{'id': str(UUID(i))} for i in ids]}


def value(page, name, kind='rich_text'):
    v = page.get('properties', {}).get(name, {}).get(kind)
    if kind in ('rich_text', 'title'):
        text = ''.join(x.get('plain_text', x.get('text', {}).get('content', '')) for x in v or [])
        return text.replace('\\:', ':') if name == '자동화 키' else text
    if kind == 'relation':
        return [str(UUID(x['id'])) for x in v or []]
    if kind == 'select':
        return (v or {}).get('name')
    return v


def block(kind, text):
    return {'object': 'block', 'type': kind, kind: {'rich_text': rt(text)}}


def note_body():
    return [block('heading_2', '핵심 개념'), block('paragraph', ''),
            block('heading_2', '수업 필기'), block('paragraph', ''),
            block('heading_2', '질문 · 다시 볼 부분'), block('paragraph', '')]


def relation_filter(name, page):
    return {'property': name, 'relation': {'contains': str(UUID(page))}}


def parse_slots(days, times):
    """Accept one range shared by days or explicit day/range pairs; reject ambiguity."""
    pattern = r'(\d{1,2}:\d{2})\s*[-~–]\s*(\d{1,2}:\d{2})'
    times = times.strip()
    common = re.fullmatch(pattern, times)
    slots = []
    if common:
        if not days or any(d not in DAYS for d in days):
            raise AcademicError('요일을 선택하세요.')
        slots = [(DAYS.index(d), *common.groups()) for d in days]
    else:
        for item in re.split(r'[;\n]+', times):
            match = re.fullmatch(r'\s*([월화수목금토일])\s*' + pattern + r'\s*', item)
            if not match:
                raise AcademicError('시간 형식: 09:00-10:30 또는 월 09:00-10:30; 수 13:00-14:30')
            d, a, b = match.groups()
            slots.append((DAYS.index(d), a, b))
    output = []
    for day, a, b in slots:
        try:
            start = datetime.strptime(a, '%H:%M').time()
            end = datetime.strptime(b, '%H:%M').time()
        except ValueError:
            raise AcademicError('유효한 24시간제 시각을 입력하세요.') from None
        if start >= end:
            raise AcademicError('종료 시각은 시작 시각보다 늦어야 합니다.')
        output.append((day, start, end))
    output = sorted(set(output))
    for prev, curr in zip(output, output[1:]):
        if prev[0] == curr[0] and prev[2] > curr[1]:
            raise AcademicError('같은 강의의 수업 시간이 겹칩니다.')
    return output


def occurrences(course, term):
    period = value(term, '기간', 'date') or {}
    try:
        first = date.fromisoformat(period['start'][:10])
        last = date.fromisoformat(period['end'][:10])
    except (KeyError, TypeError, ValueError):
        raise AcademicError('학기 기간의 시작일과 종료일을 지정하세요.') from None
    if not 0 <= (last - first).days <= 366:
        raise AcademicError('학기 기간은 1일부터 최대 367일까지입니다.')
    days = [d['name'] for d in value(course, '요일', 'multi_select') or []]
    slots = parse_slots(days, value(course, '시간'))
    current = first
    while current <= last:
        for index, (weekday, start, end) in enumerate(slots):
            if current.weekday() == weekday:
                # Stable across time edits: retain existing lessons/notes, never overwrite.
                key = f"class:{course['id']}:{term['id']}:{current}:{index}"
                yield key, {'start': datetime.combine(current, start, TZ).isoformat(),
                            'end': datetime.combine(current, end, TZ).isoformat()}
        current += timedelta(days=1)


def allowed_download(url):
    p = urlparse(url)
    host = p.hostname or ''
    # Only Notion-owned uploaded-file locations. No arbitrary external URL fetching.
    return (p.scheme == 'https' and not p.username and not p.password and p.port in (None, 443)
            and (host == 'prod-files-secure.s3.us-west-2.amazonaws.com'
                 or host == 's3.us-west-2.amazonaws.com' and p.path.startswith('/secure.notion-static.com/')
                 or host.endswith('.notion.so') or host.endswith('.notion.com')))


def download_pdf(url, limit):
    if not allowed_download(url):
        raise AcademicError('외부 링크 대신 Notion 자료 속성에 PDF 파일을 직접 올려주세요.')
    try:
        with build_opener(NoRedirect).open(Request(url), timeout=45) as response:
            data = response.read(limit + 1)
    except (HTTPError, URLError, TimeoutError):
        raise AcademicError('PDF 다운로드 실패. 다음 실행에서 다시 시도합니다.') from None
    if len(data) > limit:
        raise AcademicError('PDF는 파일당 최대 20MB입니다. 원본을 나누어 올려주세요.')
    if not data.startswith(b'%PDF-'):
        raise AcademicError('유효한 PDF 파일이 아닙니다.')
    return data


def render_pdf(data, max_pages=100):
    import pypdfium2 as pdfium
    try:
        doc = pdfium.PdfDocument(data)
    except Exception:
        raise AcademicError('PDF를 열 수 없습니다. 암호와 파일 손상을 확인하세요.') from None
    try:
        if len(doc) > max_pages:
            raise AcademicError(f'PDF는 파일당 {max_pages}쪽 이하로 나누어주세요.')
        for i in range(len(doc)):
            page = doc[i]
            try:
                width, height = page.get_size()
                if width <= 0 or height <= 0:
                    raise AcademicError('유효하지 않은 PDF 용지 크기입니다.')
                bitmap = page.render(scale=min(2, 2000 / max(width, height)))
                try:
                    im = bitmap.to_pil()
                    out = io.BytesIO()
                    im.save(out, format='PNG')
                    yield i + 1, out.getvalue(), len(doc)
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        doc.close()


class API:
    def __init__(self, token):
        self.token = token

    def request(self, method, path, body=None, multipart=None):
        if not path.startswith('/') or path.startswith('//'):
            raise AcademicError('잘못된 API 경로')
        headers = {'Authorization': 'Bearer ' + self.token, 'Notion-Version': '2026-03-11'}
        if multipart:
            data, mime = multipart
            headers['Content-Type'] = mime
        else:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(body).encode() if body is not None else None
        for attempt in range(4):
            try:
                with build_opener(NoRedirect).open(Request('https://api.notion.com/v1' + path,
                        data=data, headers=headers, method=method), timeout=45) as response:
                    result = json.load(response)
                time.sleep(0.35)
                return result
            except HTTPError as e:
                safe_retry = method == 'GET' or path.endswith('/query') or e.code == 429
                if safe_retry and (e.code == 429 or e.code >= 500) and attempt < 3:
                    time.sleep(min(2 ** (attempt + 1), 15))
                    continue
                raise AcademicError(f'Notion HTTP {e.code}. 접근 권한·속성·연결 키를 확인하세요.') from None
            except (URLError, TimeoutError):
                # A mutation may already have succeeded. Do not blindly replay it.
                raise AcademicError('Notion 응답 지연. 다음 실행에서 저장 상태 확인 후 재개합니다.') from None

    def query(self, source):
        result, cursor = [], None
        while True:
            body = {'page_size': 100}
            if cursor:
                body['start_cursor'] = cursor
            page = self.request('POST', f'/data_sources/{source}/query', body)
            result += page['results']
            if not page.get('has_more'):
                return result
            cursor = page['next_cursor']

    def children(self, parent):
        result, cursor = [], None
        while True:
            q = {'page_size': 100}
            if cursor:
                q['start_cursor'] = cursor
            data = self.request('GET', f'/blocks/{parent}/children?' + urlencode(q))
            result += data['results']
            if not data.get('has_more'):
                return result
            cursor = data['next_cursor']

    def create(self, source, props, children=None):
        return self.request('POST', '/pages', {
            'parent': {'type': 'data_source_id', 'data_source_id': source},
            'properties': props, 'children': children or []})

    def update(self, page, props):
        return self.request('PATCH', f'/pages/{page}', {'properties': props})

    def upload(self, png):
        upload = self.request('POST', '/file_uploads', {
            'mode': 'single_part', 'filename': 'lecture-page.png', 'content_type': 'image/png'})
        boundary = uuid4().hex
        payload = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="lecture-page.png"\r\n'
                   'Content-Type: image/png\r\n\r\n').encode() + png + f'\r\n--{boundary}--\r\n'.encode()
        self.request('POST', f"/file_uploads/{upload['id']}/send",
                     multipart=(payload, 'multipart/form-data; boundary=' + boundary))
        return upload['id']


class Engine:
    def __init__(self, api, config):
        self.api, self.config = api, config
        self.sources = config['sources']
        self.rows, self.schemas = {}, {}
        self.failures = []
        self.pdf_budget = config.get('pages_per_run', 30)

    def load(self):
        required = {
            'terms': {'학기': 'title', '기간': 'date'},
            'courses': {'강의명': 'title', '시간': 'rich_text', '요일': 'multi_select',
                        '학기': 'relation', '수업 생성 요청': 'checkbox', '자동화 상태': 'rich_text'},
            'events': {'이름': 'title', '일정': 'date', '강의': 'relation', '학기': 'relation',
                       '종류': 'select', '원래 수업': 'relation', '보강 일정': 'relation',
                       '수업 필기': 'relation', '자동화 키': 'rich_text', '자동화 상태': 'rich_text'},
            'notes': {'제목': 'title', '자료': 'files', '원본 필기': 'relation',
                      '자동화 키': 'rich_text', '변환 상태': 'rich_text', '쪽 번호': 'number',
                      'PDF 처리 지문': 'rich_text',
                      '강의': 'relation', '관련 일정': 'relation', '수업일': 'date'}}
        for name, source in self.sources.items():
            schema = self.api.request('GET', f'/data_sources/{source}')['properties']
            for field, kind in required[name].items():
                if schema.get(field, {}).get('type') != kind:
                    raise AcademicError(f'{name}: {field} 속성 이름/유형 확인 필요')
            self.schemas[name] = schema
            self.rows[name] = [p for p in self.api.query(source)
                               if not p.get('archived') and not p.get('in_trash')]

    def status(self, page, field, message):
        if value(page, field) != message:
            self.api.update(page['id'], {field: txt(message)})
            page.setdefault('properties', {})[field] = txt(message)

    def create_once(self, kind, key, props, body=None):
        matches = [p for p in self.rows[kind] if value(p, '자동화 키') == key]
        if matches:
            return matches[0]
        page = self.api.create(self.sources[kind], {**props, '자동화 키': txt(key)}, body)
        self.rows[kind].append(page)
        return page

    def lessons(self, course):
        if not value(course, '수업 생성 요청', 'checkbox'):
            return
        term_ids = value(course, '학기', 'relation')
        terms = [t for t in self.rows['terms'] if t['id'] in term_ids]
        if len(terms) != 1:
            raise AcademicError('강의에 학기를 정확히 하나 연결하세요.')
        planned = list(occurrences(course, terms[0]))
        for key, dates in planned:
            self.create_once('events', key, {
                '이름': title(value(course, '강의명', 'title') + ' · ' + dates['start'][:10]),
                '강의': rel([course['id']]), '학기': rel(term_ids),
                '종류': {'select': {'name': '수업'}}, '진행': {'select': {'name': '예정'}},
                '일정': {'date': dates}},
                [block('paragraph', '위 수업 필기 속성을 열어 필기하세요. 자료가 없어도 기록할 수 있습니다.')])
        self.api.update(course['id'], {'수업 생성 요청': {'checkbox': False}})
        self.status(course, '자동화 상태', f'수업 {len(planned)}회 확인 완료 · 기존 일정/필기는 보존')

    def event_note(self, event):
        courses = value(event, '강의', 'relation')
        if not value(event, '학기', 'relation') and len(courses) == 1:
            course = next((c for c in self.rows['courses'] if c['id'] == courses[0]), None)
            if course:
                self.api.update(event['id'], {'학기': rel(value(course, '학기', 'relation'))})
        if value(event, '종류', 'select') not in ('수업', '보강'):
            return
        if value(event, '수업 필기', 'relation'):
            return
        matching = [n for n in self.rows['notes'] if event['id'] in value(n, '관련 일정', 'relation')
                    and not value(n, '원본 필기', 'relation')]
        note = matching[0] if matching else self.create_once('notes', 'note:' + event['id'], {
            '제목': title(value(event, '이름', 'title') + ' · 필기'), '강의': rel(courses),
            '관련 일정': rel([event['id']]), '수업일': {'date': value(event, '일정', 'date')}}, note_body())
        self.api.update(event['id'], {'수업 필기': rel([note['id']])})

    def makeup(self, event):
        if value(event, '종류', 'select') != '보강':
            return
        originals = value(event, '원래 수업', 'relation')
        if not originals:
            self.status(event, '자동화 상태', '원래 수업을 연결하면 휴강·보강이 함께 표시됩니다.')
            return
        original = next((p for p in self.rows['events'] if p['id'] in originals), None)
        if len(originals) != 1 or not original or original['id'] == event['id']:
            raise AcademicError('같은 강의의 원래 수업 하나를 선택하세요.')
        if value(original, '종류', 'select') not in ('수업', '휴강'):
            raise AcademicError('원래 수업은 수업 또는 휴강 항목이어야 합니다.')
        if not value(event, '일정', 'date'):
            raise AcademicError('보강 날짜와 시간을 지정하세요.')
        courses = value(original, '강의', 'relation')
        if not courses or (value(event, '강의', 'relation') and value(event, '강의', 'relation') != courses):
            raise AcademicError('보강과 원래 수업의 강의가 다릅니다.')
        other = [p for p in self.rows['events'] if p['id'] != event['id']
                 and value(p, '종류', 'select') == '보강'
                 and original['id'] in value(p, '원래 수업', 'relation')]
        if other:
            raise AcademicError('이 수업에 다른 보강이 연결되어 있습니다. 중복 여부를 확인하세요.')
        self.api.update(event['id'], {'강의': rel(courses), '학기': rel(value(original, '학기', 'relation'))})
        event['properties']['강의'] = rel(courses)
        self.api.update(original['id'], {'종류': {'select': {'name': '휴강'}},
                        '보강 일정': rel([event['id']])})
        original['properties']['종류'] = {'select': {'name': '휴강'}}
        self.status(event, '자동화 상태', '원래 수업 휴강 표시 · 보강 연결 완료')

    def ensure_view(self, parent, name, kind, source, filter_=None, sort=None, date_field=None,
                    week=False, database=None):
        databases = [database] if database else [b['id'] for b in self.api.children(parent)
                                                if b['type'] == 'child_database']
        for db in databases:
            cursor = None
            while True:
                params = {'database_id': db, 'page_size': 100}
                if cursor:
                    params['start_cursor'] = cursor
                views = self.api.request('GET', '/views?' + urlencode(params))
                if any(v.get('name') == name for v in views['results']):
                    return
                if not views.get('has_more'):
                    break
                cursor = views['next_cursor']
        payload = {'data_source_id': self.sources[source], 'name': name, 'type': kind}
        if database:
            payload['database_id'] = database
        else:
            payload['create_database'] = {'parent': {'type': 'page_id', 'page_id': parent},
                                           'show_data_source_title': False}
        if filter_:
            payload['filter'] = filter_
        if sort:
            payload['sorts'] = sort
        if date_field:
            payload['configuration'] = {'type': 'calendar',
                'date_property_id': self.schemas[source][date_field]['id'],
                'view_range': 'week' if week else 'month', 'show_weekends': True}
        self.api.request('POST', '/views', payload)

    def course_pages(self, course):
        children = self.api.children(course['id'])
        pages = {b['child_page']['title']: b['id'] for b in children if b['type'] == 'child_page'}
        for name in ('강의 개요', '수업 필기', '과목 일정', '시험 대비'):
            if name not in pages:
                page = self.api.request('POST', '/pages', {
                    'parent': {'type': 'page_id', 'page_id': course['id']},
                    'properties': {'title': title(name)},
                    'children': [block('paragraph', '강의 홈으로 돌아가려면 위 경로를 선택하세요.')]})
                pages[name] = page['id']
        base = relation_filter('강의', course['id'])
        self.ensure_view(pages['과목 일정'], '해야 할 일 · 제출', 'table', 'events',
                         {'and': [base, {'or': [
                             {'property': '종류', 'select': {'equals': kind}}
                             for kind in ('과제', '시험', '발표', '보강')]}]},
                         [{'property': '일정', 'direction': 'ascending'}])
        self.ensure_view(pages['수업 필기'], '빠른 필기 추가', 'table', 'notes',
                         {'and': [base, {'property': '원본 필기', 'relation': {'is_empty': True}}]},
                         [{'property': '수업일', 'direction': 'descending'}])
        self.ensure_view(pages['과목 일정'], '빠른 과제 추가', 'table', 'events',
                         {'and': [base, {'property': '종류', 'select': {'equals': '과제'}}]},
                         [{'property': '일정', 'direction': 'ascending'}])
        self.ensure_view(pages['과목 일정'], '강의 캘린더', 'calendar', 'events', base, date_field='일정')
        self.ensure_view(pages['시험 대비'], '시험 범위 필기', 'table', 'notes',
                         {'and': [base, {'property': '시험 포함', 'checkbox': {'equals': True}}]})
        self.ensure_view(pages['시험 대비'], '미해결 질문', 'table', 'notes',
                         {'and': [base, {'property': '질문', 'rich_text': {'is_not_empty': True}},
                          {'property': '질문 해결', 'checkbox': {'equals': False}}]})
        self.ensure_view(pages['시험 대비'], '시험 일정 · 범위', 'table', 'events',
                         {'and': [base, {'property': '종류', 'select': {'equals': '시험'}}]})

    def pdf_notes(self, note):
        if value(note, '원본 필기', 'relation'):
            return
        files = value(note, '자료', 'files') or []
        pdfs = [f for f in files if f.get('name', '').lower().endswith('.pdf')]
        if not pdfs:
            return
        manifest = hashlib.sha256(json.dumps([
            [f.get('name'), urlparse(f.get('file', {}).get('url', '')).path]
            for f in pdfs], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if value(note, 'PDF 처리 지문') == manifest:
            return
        self.ensure_view(note['id'], 'PDF 쪽별 필기', 'table', 'notes',
                         relation_filter('원본 필기', note['id']),
                         [{'property': '제목', 'direction': 'ascending'},
                          {'property': '쪽 번호', 'direction': 'ascending'}])
        for f in pdfs:
            url = f.get('file', {}).get('url')
            if not url:
                raise AcademicError('PDF 외부 링크 대신 파일을 직접 첨부하세요.')
            data = download_pdf(url, self.config['max_pdf_bytes'])
            digest = hashlib.sha256(data).hexdigest()
            prefix = f"pdf:{note['id']}:{digest}:"
            for number, png, count in render_pdf(data, self.config['max_pdf_pages']):
                key = prefix + str(number)
                if any(value(p, '자동화 키') == key for p in self.rows['notes']):
                    continue
                if self.pdf_budget <= 0:
                    self.status(note, '변환 상태', '분할 진행 중 · 다음 실행에서 이어서 처리')
                    return
                upload = self.api.upload(png)
                image = {'object': 'block', 'type': 'image', 'image': {
                    'type': 'file_upload', 'file_upload': {'id': upload},
                    'caption': rt(f"{f['name']} · {number}/{count}쪽")}}
                columns = {'object': 'block', 'type': 'column_list', 'column_list': {'children': [
                    {'object': 'block', 'type': 'column', 'column': {'children': [image]}},
                    {'object': 'block', 'type': 'column', 'column': {'children': note_body()}}]}}
                self.create_once('notes', key, {
                    '제목': title(f"{f['name']} · {number:03d}쪽"), '원본 필기': rel([note['id']]),
                    '쪽 번호': {'number': number}, '강의': rel(value(note, '강의', 'relation')),
                    '관련 일정': rel(value(note, '관련 일정', 'relation')),
                    '수업일': {'date': value(note, '수업일', 'date')},
                    '시험 포함': {'checkbox': bool(value(note, '시험 포함', 'checkbox'))},
                    '변환 상태': txt('쪽별 필기 준비 완료')},
                    [columns])
                self.pdf_budget -= 1
        self.api.update(note['id'], {'PDF 처리 지문': txt(manifest)})
        self.status(note, '변환 상태', 'PDF 쪽별 필기 준비 완료 · 원본과 기존 필기 보존')

    def safe(self, page, field, fn):
        try:
            fn(page)
        except AcademicError as e:
            self.failures.append(str(e))
            self.status(page, field, '확인 필요 · ' + str(e))

    def run(self):
        self.load()
        for term in self.rows['terms']:
            try:
                self.ensure_view(term['id'], '이번 학기 강의', 'gallery', 'courses',
                                 relation_filter('학기', term['id']))
            except AcademicError as e:
                self.failures.append(str(e))
        try:
            self.ensure_view(None, '주간 캘린더', 'calendar', 'events', date_field='일정', week=True,
                             database=self.config['weekly_database'])
        except AcademicError as e:
            self.failures.append(str(e))
        for course in self.rows['courses']:
            self.safe(course, '자동화 상태', self.course_pages)
            self.safe(course, '자동화 상태', self.lessons)
        for event in self.rows['events']:
            self.safe(event, '자동화 상태', self.makeup)
        for event in self.rows['events']:
            self.safe(event, '자동화 상태', self.event_note)
        for note in list(self.rows['notes']):
            self.safe(note, '변환 상태', self.pdf_notes)
        if self.failures:
            raise AcademicError(f'{len(self.failures)}건 확인 필요. Notion 자동화 상태/변환 상태를 확인하세요.')


def main():
    token = os.environ.get('NOTION_TOKEN', '').strip()
    if not token:
        raise AcademicError('설정 대기: GitHub Actions secret에 NOTION_TOKEN을 등록하세요. 실제 연동은 실행되지 않았습니다.')
    config = json.loads((ROOT / '.github/academic-sync.json').read_text())
    if os.environ.get('GITHUB_REPOSITORY', config['repository']) != config['repository']:
        raise AcademicError('등록된 저장소에서만 실행할 수 있습니다.')
    engine = Engine(API(token), config)
    engine.run()
    message = '학업 자동화 실행 완료. 입력된 수업 생성 요청·PDF·보강을 처리했습니다.'
    print(message)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as out:
            out.write(message + '\n')


if __name__ == '__main__':
    try:
        main()
    except AcademicError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
