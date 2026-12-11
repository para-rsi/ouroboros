"""Read accounting fields from an SSE stream without delaying its forwarding."""
import json

MAX_EVENT = 1024 * 1024


def _counts(usage, fields, details):
    result = {key: usage.get(source) for key, source in fields.items()}
    for key, (section, name) in details.items():
        doc = usage.get(section)
        result[key] = doc.get(name) if isinstance(doc, dict) else None
    return {key: value for key, value in result.items() if type(value) is int and value >= 0}


class StreamUsage:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.tail = b''
        self.data = []
        self.size = 0
        self.skipping = self.completed = self.chat_finished = self.chat_usage = False
        self.event = self.response_id = self.model = None
        self.usage = {}

    def feed(self, chunk):
        *lines, self.tail = (self.tail + chunk).split(b'\n')
        for line in lines:
            if not self.skipping and self.size + len(line) > MAX_EVENT:
                self.skipping = True
                self.data.clear()
            if line.rstrip(b'\r') == b'':
                if self.data and not self.skipping:
                    self._event(b'\n'.join(self.data))
                self.data.clear()
                self.size, self.skipping, self.event = 0, False, None
            elif not self.skipping:
                field, _, value = line.rstrip(b'\r').partition(b':')
                self.size += len(line)
                if field == b'data':
                    self.data.append(value.removeprefix(b' '))
                elif field == b'event':
                    self.event = value.strip().decode(errors='replace')
        if len(self.tail) > MAX_EVENT:
            self.tail = b''
            self.skipping = True
            self.data.clear()

    def _event(self, data):
        if data == b'[DONE]':
            if self.endpoint == '/v1/chat/completions':
                self.completed = self.chat_finished
            return
        try:
            event = json.loads(data)
        except (ValueError, RecursionError):
            return
        if not isinstance(event, dict):
            return
        kind = event.get('type') or self.event
        if self.endpoint == '/v1/responses':
            doc = event.get('response')
            if isinstance(doc, dict):
                self._identifiers(doc)
                if kind == 'response.completed' and doc.get('status') in (None, 'completed'):
                    self._openai(doc.get('usage'))
                    self.completed = True
        elif self.endpoint == '/v1/chat/completions':
            self._identifiers(event)
            if isinstance(event.get('choices'), list):
                self.chat_finished |= any(isinstance(choice, dict) and bool(choice.get('finish_reason'))
                                          for choice in event['choices'])
            self._openai(event.get('usage'), chat=True)
            self.chat_usage = 'input_tokens' in self.usage and 'output_tokens' in self.usage
        elif kind == 'message_start' and isinstance(event.get('message'), dict):
            self._identifiers(event['message'])
            self._anthropic(event['message'].get('usage'))
        elif kind == 'message_delta':
            self._anthropic(event.get('usage'))
        elif kind == 'message_stop':
            self.completed = True

    def _identifiers(self, doc):
        if isinstance(doc.get('id'), str) and doc['id']:
            self.response_id = doc['id']
        if isinstance(doc.get('model'), str) and doc['model']:
            self.model = doc['model']

    def _openai(self, usage, *, chat=False):
        if isinstance(usage, dict):
            source, target = ('prompt', 'completion') if chat else ('input', 'output')
            self.usage.update(_counts(usage, {'input_tokens': f'{source}_tokens', 'output_tokens': f'{target}_tokens'},
                                      {'cached_input_tokens': (f'{source}_tokens_details', 'cached_tokens'),
                                       'cache_write_input_tokens': (f'{source}_tokens_details', 'cache_write_tokens'),
                                       'reasoning_output_tokens': (f'{target}_tokens_details', 'reasoning_tokens')}))

    def _anthropic(self, usage):
        if isinstance(usage, dict):
            counts = _counts(usage, {'input_tokens': 'input_tokens', 'output_tokens': 'output_tokens',
                                    'cached_input_tokens': 'cache_read_input_tokens',
                                    'cache_write_input_tokens': 'cache_creation_input_tokens'}, {})
            if 'input_tokens' in counts:
                self.usage['uncached_input'] = counts.pop('input_tokens')
            self.usage.update(counts)

    def receipt(self, clean):
        usage = self.usage.copy()
        if 'uncached_input' in usage:
            usage['input_tokens'] = (usage.pop('uncached_input') + usage.get('cached_input_tokens', 0) +
                                     usage.get('cache_write_input_tokens', 0))
        complete = self.completed or (clean and self.chat_finished and self.chat_usage)
        return dict(upstream_response_id=self.response_id, upstream_model=self.model,
                    usage=usage or None, stream_complete=complete)
