import pytest

from gateway.sse import SSEParser, has_output, is_usage_only, parse_chunk


def parse(*chunks):
    parser = SSEParser()
    return [event for chunk in chunks for event in parser.feed(chunk)]


def test_every_possible_split_gives_the_same_events():
    for stream in (b"data: one\n\ndata: two\n\n", b"data: one\r\n\r\ndata: two\r\n\r\n"):
        for i in range(len(stream)):
            assert parse(stream[:i], stream[i:]) == [b"one", b"two"], i
        assert parse(*(stream[i : i + 1] for i in range(len(stream)))) == [b"one", b"two"]


def test_split_inside_a_multi_byte_character():
    stream = "data: नमस्ते 👋\n\n".encode()
    for i in range(len(stream)):
        assert parse(stream[:i], stream[i:]) == ["नमस्ते 👋".encode()]


def test_comments_and_other_fields_are_skipped():
    assert parse(b": keep-alive\n\nevent: x\ndata:tight\nid: 1\n\n") == [b"tight"]


def test_incomplete_event_is_not_returned():
    assert parse(b"data: unfinished") == []


@pytest.mark.parametrize(
    ("delta", "finish_reason", "expected"),
    [
        ({"role": "assistant"}, None, False),
        ({"role": "assistant", "content": ""}, None, False),
        ({"content": None}, None, False),
        ({"content": "hi"}, None, True),
        ({"reasoning_content": "hmm"}, None, True),
        ({"tool_calls": [{"index": 0}]}, None, True),
        ({}, "stop", True),
    ],
)
def test_what_counts_as_a_first_token(delta, finish_reason, expected):
    chunk = {"choices": [{"delta": delta, "finish_reason": finish_reason}]}
    assert has_output(chunk) is expected


def test_usage_only_chunk():
    assert is_usage_only({"choices": [], "usage": {"total_tokens": 3}})
    assert not is_usage_only({"choices": [{}], "usage": {"total_tokens": 3}})
    assert not is_usage_only({"choices": [], "usage": None})


def test_unparseable_data_is_treated_as_empty():
    assert parse_chunk(b"not json") == {}
    assert parse_chunk(b"[1]") == {}
