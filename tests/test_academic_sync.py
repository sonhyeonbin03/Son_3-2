import copy
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import academic_sync as a


def page(**properties):
    return {'id': str(uuid4()), 'properties': properties}


def sample_pdf():
    """Two tiny valid vector PDF pages, red then blue; no third-party PDF author needed."""
    objs = [b'<< /Type /Catalog /Pages 2 0 R >>',
            b'<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>']
    for number, color in [(3, b'1 0 0'), (5, b'0 0 1')]:
        stream = color + b' rg 0 0 100 100 re f'
        objs += [f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents {number+1} 0 R /Resources << >> >>'.encode(),
                 b'<< /Length ' + str(len(stream)).encode() + b' >>\nstream\n' + stream + b'\nendstream']
    data = b'%PDF-1.4\n'
    offsets = [0]
    for i, obj in enumerate(objs, 1):
        offsets.append(len(data))
        data += str(i).encode() + b' 0 obj\n' + obj + b'\nendobj\n'
    xref = len(data)
    data += b'xref\n0 7\n0000000000 65535 f \n'
    data += b''.join(f'{offset:010d} 00000 n \n'.encode() for offset in offsets[1:])
    return data + f'trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF'.encode()


class FakeAPI:
    def __init__(self):
        self.created = []
        self.updates = []
        self.uploads = []
        self.requests = []
        self.blocks = {}
        self.views = {}

    def create(self, source, props, children=None):
        p = page(**copy.deepcopy(props))
        self.created.append((source, p, children))
        return p

    def update(self, id_, props):
        self.updates.append((id_, props))

    def children(self, parent):
        return self.blocks.get(parent, [])

    def request(self, method, path, body=None):
        self.requests.append((method, path, copy.deepcopy(body)))
        if method == 'GET' and path.startswith('/views?'):
            return {'results': self.views.get(path, []), 'has_more': False}
        if path == '/pages':
            return page()
        return {'id': str(uuid4())}

    def upload(self, png):
        self.uploads.append(png)
        return str(uuid4())


class AcademicTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeAPI()
        self.engine = a.Engine(self.api, {'sources': {k: k for k in ['terms', 'courses', 'events', 'notes']},
            'max_pdf_bytes': 20971520, 'max_pdf_pages': 100, 'pages_per_run': 30})
        self.engine.rows = {k: [] for k in ['terms', 'courses', 'events', 'notes']}
        self.term = page(기간={'date': {'start': '2026-11-09', 'end': '2026-11-22'}})
        self.course = page(강의명=a.title('테스트 강의'), 학기=a.rel([self.term['id']]),
            요일={'multi_select': [{'name': '월'}, {'name': '수'}]}, 시간=a.txt('09:00-10:30'),
            **{'수업 생성 요청': {'checkbox': True}})
        self.engine.rows['terms'] = [self.term]
        self.engine.rows['courses'] = [self.course]

    def test_semester_boundaries_and_korean_timezone(self):
        events = list(a.occurrences(self.course, self.term))
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0][1]['start'], '2026-11-09T09:00:00+09:00')
        self.assertEqual(events[-1][1]['start'][:10], '2026-11-18')

    def test_day_specific_slots(self):
        slots = a.parse_slots([], '월 09:00-10:00; 수 13:00-14:30')
        self.assertEqual([(p[0], p[1].hour) for p in slots], [(0, 9), (2, 13)])

    def test_reject_ambiguous_or_overlapping_times(self):
        for times in ['9시', '25:00-26:00', '10:00-09:00', '월 09:00-11:00; 월 10:00-12:00']:
            with self.subTest(times=times), self.assertRaises(a.AcademicError):
                a.parse_slots(['월'], times)

    def test_missing_period_never_generates(self):
        self.term['properties']['기간'] = {'date': None}
        with self.assertRaises(a.AcademicError):
            self.engine.lessons(self.course)
        self.assertEqual(self.api.created, [])

    def test_repeat_generation_is_idempotent_and_preserves_cancelled(self):
        self.engine.lessons(self.course)
        self.engine.rows['events'][0]['properties']['종류'] = {'select': {'name': '휴강'}}
        self.engine.lessons(self.course)
        self.assertEqual(len(self.api.created), 4)
        self.assertEqual(a.value(self.engine.rows['events'][0], '종류', 'select'), '휴강')

    def test_no_opt_in_no_classes(self):
        self.course['properties']['수업 생성 요청'] = {'checkbox': False}
        self.engine.lessons(self.course)
        self.assertFalse(self.api.created)

    def test_class_gets_one_note_even_after_retry(self):
        event = page(이름=a.title('수업'), 종류={'select': {'name': '수업'}}, 강의=a.rel([self.course['id']]))
        self.engine.event_note(event)
        self.engine.event_note(event)
        self.assertEqual(len(self.engine.rows['notes']), 1)
        self.assertEqual(a.value(self.engine.rows['notes'][0], '관련 일정', 'relation'), [event['id']])
        self.assertGreater(len(self.api.created[0][2]), 0)

    def test_existing_manual_note_reused(self):
        event = page(이름=a.title('수업'), 종류={'select': {'name': '수업'}})
        manual = page(**{'관련 일정': a.rel([event['id']])})
        self.engine.rows['notes'].append(manual)
        self.engine.event_note(event)
        self.assertFalse(self.api.created)
        self.assertEqual(self.api.updates[-1][1]['수업 필기'], a.rel([manual['id']]))

    def makeup_pair(self):
        original = page(종류={'select': {'name': '수업'}}, 강의=a.rel([self.course['id']]), 학기=a.rel([self.term['id']]))
        makeup = page(종류={'select': {'name': '보강'}}, 일정={'date': {'start': '2026-11-13T13:00:00+09:00'}},
                      **{'원래 수업': a.rel([original['id']])})
        self.engine.rows['events'] = [original, makeup]
        return original, makeup

    def test_makeup_links_both_directions(self):
        original, makeup = self.makeup_pair()
        self.engine.makeup(makeup)
        self.assertEqual(a.value(original, '종류', 'select'), '휴강')
        self.assertTrue(any(p.get('보강 일정') == a.rel([makeup['id']]) for _, p in self.api.updates))

    def test_makeup_other_course_is_rejected(self):
        _, makeup = self.makeup_pair()
        makeup['properties']['강의'] = a.rel([str(uuid4())])
        with self.assertRaises(a.AcademicError):
            self.engine.makeup(makeup)
        self.assertFalse(self.api.updates)

    def test_duplicate_makeup_is_rejected(self):
        original, makeup = self.makeup_pair()
        extra = copy.deepcopy(makeup)
        extra['id'] = str(uuid4())
        self.engine.rows['events'].append(extra)
        with self.assertRaises(a.AcademicError):
            self.engine.makeup(makeup)
        self.assertFalse(self.api.updates)

    def test_render_preserves_order_and_color(self):
        from PIL import Image
        rendered = list(a.render_pdf(sample_pdf()))
        self.assertEqual([p[0] for p in rendered], [1, 2])
        self.assertEqual(Image.open(io.BytesIO(rendered[0][1])).getpixel((50, 50))[:3], (255, 0, 0))
        self.assertEqual(Image.open(io.BytesIO(rendered[1][1])).getpixel((50, 50))[:3], (0, 0, 255))

    def test_pdf_limit_and_invalid_file(self):
        with self.assertRaises(a.AcademicError):
            list(a.render_pdf(sample_pdf(), 1))
        with self.assertRaises(a.AcademicError):
            list(a.render_pdf(b'not pdf'))

    def test_download_does_not_allow_external_or_private_hosts(self):
        for url in ['http://localhost/a.pdf', 'https://127.0.0.1/a.pdf',
                    'https://notion.so.evil.test/a.pdf', 'https://evil.test/a.pdf',
                    'https://user:password@www.notion.so/a.pdf']:
            self.assertFalse(a.allowed_download(url))
        self.assertTrue(a.allowed_download('https://prod-files-secure.s3.us-west-2.amazonaws.com/a.pdf?token=example'))

    def test_pdf_resume_does_not_duplicate_or_overwrite_notes(self):
        note = page(제목=a.title('자료'), 강의=a.rel([self.course['id']]),
                    자료={'files': [{'name': 'slides.pdf', 'file': {'url': 'https://www.notion.so/a.pdf'}}]})
        self.engine.pdf_budget = 1
        with patch.object(a, 'download_pdf', return_value=sample_pdf()):
            self.engine.pdf_notes(note)
            self.assertEqual(len(self.engine.rows['notes']), 1)
            self.engine.pdf_budget = 10
            self.engine.pdf_notes(note)
            self.assertEqual(len(self.engine.rows['notes']), 2)
            self.assertEqual(len(self.api.uploads), 2)
            self.engine.pdf_notes(note)
            self.assertEqual(len(self.api.uploads), 2)
        self.assertEqual([a.value(p, '쪽 번호', 'number') for p in self.engine.rows['notes']], [1, 2])

    def test_pdf_child_never_recursively_splits(self):
        child = page(**{'원본 필기': a.rel([str(uuid4())])})
        self.engine.pdf_notes(child)
        self.assertFalse(self.api.requests)

    def test_mcp_escaped_identity_keys_are_reused(self):
        existing = page(**{'자동화 키': a.txt('pdf\\:source\\:hash:1')})
        self.engine.rows['notes'] = [existing]
        found = self.engine.create_once('notes', 'pdf:source:hash:1', {'제목': a.title('unused')})
        self.assertEqual(found['id'], existing['id'])
        self.assertFalse(self.api.created)

    def test_week_view_uses_calendar_range_not_next_seven_days(self):
        self.engine.schemas = {'events': {'일정': {'id': 'date-id'}}}
        self.engine.ensure_view(None, '주간 캘린더', 'calendar', 'events',
                                date_field='일정', week=True, database='known-db')
        body = self.api.requests[-1][2]
        self.assertEqual(body['configuration']['view_range'], 'week')
        self.assertNotIn('filter', body)

    def test_existing_view_is_reused(self):
        self.api.views['/views?database_id=known-db&page_size=100'] = [{'name': '주간 캘린더'}]
        self.engine.ensure_view(None, '주간 캘린더', 'calendar', 'events', database='known-db')
        self.assertFalse(any(m == 'POST' for m, _, _ in self.api.requests))


if __name__ == '__main__':
    unittest.main()
