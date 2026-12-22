import json
import random

from talker_voice.structured import IncrementalSayParser, reply_format


def _stream(text: str, parser: IncrementalSayParser, sizes=(1, 2, 3, 5, 8)):
    rnd = random.Random(0)
    said, action = "", None
    i = 0
    while i < len(text):
        n = rnd.choice(sizes)
        ev = parser.feed(text[i : i + n])
        i += n
        said += ev.say_delta
        action = action or ev.action
    return action, said


def test_basic_streaming_any_chunking():
    obj = {"action": "CHAT", "tone": "warm", "say": "Sure thing. It is twenty five degrees today.", "query": ""}
    for sizes in [(1,), (2,), (7,), (1, 4, 9)]:
        p = IncrementalSayParser()
        action, said = _stream(json.dumps(obj), p, sizes)
        assert (action, p.tone, said) == ("CHAT", "warm", obj["say"])
        assert p.say_done
        assert p.finalize() == obj


def test_escapes_and_unicode_split_across_tokens():
    obj = {"action": "CHAT", "say": 'He said "hi"\nthen left é \\ ok'}
    p = IncrementalSayParser()
    _, said = _stream(json.dumps(obj), p, (1,))
    assert said == 'He said "hi" then left é \\ ok'


def test_say_streams_before_json_closes():
    p = IncrementalSayParser()
    ev = p.feed('{"action": "SEARCH", "tone": "calm", "say": "Let me check')
    assert ev.action == "SEARCH" and ev.tone == "calm"
    assert ev.say_delta == "Let me check"
    assert not p.say_done


def test_query_is_not_spoken():
    p = IncrementalSayParser()
    _, said = _stream('{"action":"SEARCH","tone":"calm","say":"Checking.","query":"Who directed Jaws?"}', p)
    assert said == "Checking."


def test_cut_off_reply_is_not_acted_on():
    p = IncrementalSayParser()
    p.feed('{"action": "SEARCH", "tone": "calm", "say": "Let me check.", "query": "Who dir')
    assert p.finalize() is None


def test_only_replies_that_make_sense_can_be_written():
    def shapes(ids):
        out = {}
        for shape in reply_format(ids)["json_schema"]["schema"]["anyOf"]:
            assert shape["required"] == list(shape["properties"])
            out[shape["properties"]["action"]["enum"][0]] = shape["properties"]
        return out

    assert list(shapes([])) == ["CHAT", "SEARCH"]
    one = shapes([4])
    assert list(one) == ["CHAT", "SEARCH", "CHANGE", "STOP"] and "search" not in one["STOP"]
    two = shapes([4, 6])
    assert two["CHANGE"]["search"]["enum"] == ["4", "6"] and two["STOP"]["search"]["enum"] == ["4", "6", "all"]
    assert list(two["CHANGE"]) == ["action", "search", "tone", "say", "query"]  # generation order
    assert "query" not in two["CHAT"] and "query" not in two["STOP"]
