import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

path = Path(__file__).resolve().parents[1] / 'control/kaggle19-baseline-20261024/kaggle_discussions.py'
spec = importlib.util.spec_from_file_location('discussion_repair', path)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


class DiscussionRepairTests(unittest.TestCase):
    def test_rules_return_only_published_specific_and_foundational_pages(self):
        api=Mock();api.competition_list_pages.return_value=[
            NS(name='rules',content='Specific data boundary',is_published=True),
            NS(name='foundational-rules',content='General terms',is_published=True),
            NS(name='Description',content='A shorter overview',is_published=True)]
        result=reader.read_rules(api,'owned')
        self.assertIn('Specific data boundary',result['text'])
        self.assertNotIn('shorter overview',result['text'])
        api.competition_list_pages.return_value=[NS(name='foundational-rules',content='General terms',is_published=True)]
        with self.assertRaisesRegex(ValueError,'no permission'):
            reader.read_rules(api,'owned')

    def test_rules_accept_omitted_sdk_publication_metadata(self):
        api=Mock();api.competition_list_pages.return_value=[NS(name='rules',content='Live rules',is_published=False,_is_published=None)]
        self.assertEqual(reader.read_rules(api,'owned')['status'],'ok')

    def topic(self, slug='owned'):
        return NS(id=12, title='Official clarification', topic_url=f'/competitions/{slug}/discussion/12',
                  url=f'/competitions/{slug}/discussion/12', content='Actual topic body',
                  votes=2, comment_count=1, last_comment_post_date=None, post_date='today')

    def test_list_keeps_canonical_identity_and_sort(self):
        api = Mock()
        api.competition_list_topics.return_value = NS(topics=[self.topic()], total_count=1)
        result = reader.read_list(api, 'owned', 'votes', 2, 30)
        api.competition_list_topics.assert_called_once_with('owned', sort_by='top', page=2)
        self.assertEqual(result['topics'][0]['url'], 'https://www.kaggle.com/competitions/owned/discussion/12')

    def test_foreign_topic_is_never_relabelled(self):
        api = Mock()
        api.competition_list_topics.return_value = NS(topics=[self.topic('other')], total_count=1)
        with self.assertRaisesRegex(ValueError, 'another competition'):
            reader.read_list(api, 'owned')

    def test_empty_needs_authoritative_zero(self):
        api = Mock()
        api.competition_list_topics.return_value = NS(topics=[], total_count=0)
        self.assertTrue(reader.read_list(api, 'owned')['empty_confirmed'])
        api.competition_list_topics.return_value = NS(topics=[], total_count=5)
        with self.assertRaisesRegex(ValueError, 'Nonempty'):
            reader.read_list(api, 'owned')

    def test_network_failure_is_error_not_empty(self):
        with patch.object(reader.time, 'sleep'):
            result = reader.execute('discussion_list', 'owned', factory=Mock(side_effect=ConnectionError()))
        self.assertEqual(result['status'], 'error')
        self.assertNotIn('topics', result)

    def test_wrong_url_cannot_return_another_competitions_body(self):
        api = Mock()
        api.forums_topic_show.return_value = (self.topic('other'), [], '')
        with self.assertRaisesRegex(ValueError, 'another competition'):
            reader.read_topic(api, 'https://www.kaggle.com/competitions/owned/discussion/12')

    def test_body_and_replies_are_delivered_and_empty_body_fails(self):
        api = Mock()
        reply = NS(id=2, author_name='Organizer', post_date='today', content='Precise rule', replies=[])
        topic = self.topic()
        api.forums_topic_show.return_value = (topic, [reply], '')
        result = reader.read_topic(api, 'https://www.kaggle.com/competitions/owned/discussion/12')
        self.assertIn('Actual topic body', result['text'])
        self.assertIn('Precise rule', result['text'])
        topic.content = ''
        with self.assertRaisesRegex(ValueError, 'empty'):
            reader.read_topic(api, 'https://www.kaggle.com/competitions/owned/discussion/12')


if __name__ == '__main__':
    unittest.main()
