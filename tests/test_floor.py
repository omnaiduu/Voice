from talker_voice.floor import MAX_FILLERS, QUIET, REPLY_WAIT, SETTLE, Floor


def test_result_waits_until_nobody_is_talking():
    f = Floor(0)
    f.user_started(1)
    assert f.next_move(5, has_news=True, searching=False) is None
    f.user_stopped(6)
    assert f.next_move(6.5, has_news=True, searching=False) is None  # the reply is on its way
    f.reply_started(6.6)
    f.bot_started(7)
    assert f.next_move(8, has_news=True, searching=False) is None
    f.bot_stopped(9)
    assert f.next_move(9.1, has_news=True, searching=False) is None  # let the user get a word in
    assert f.next_move(9 + SETTLE, has_news=True, searching=False) == "announce"
    assert f.next_move(9.6 + SETTLE, has_news=True, searching=False) is None  # not twice


def test_a_cough_does_not_block_the_result_forever():
    f = Floor(0)
    f.user_started(1)
    f.user_stopped(2)  # nothing was transcribed, so no reply ever starts
    assert f.next_move(2 + REPLY_WAIT, has_news=True, searching=False) == "announce"


def test_still_searching_is_said_only_after_a_long_silence_and_not_forever():
    f, said = Floor(0), []
    for t in range(0, 60):
        if f.next_move(t, has_news=False, searching=True) == "filler":
            said.append(t)
    assert said[0] == QUIET and len(said) == MAX_FILLERS
    assert f.next_move(61, has_news=False, searching=False) is None
    assert f.next_move(70, has_news=False, searching=True) == "filler"  # a new search starts fresh


def test_interruption_frees_the_floor():
    f = Floor(0)
    f.bot_started(1)
    f.user_started(2)
    f.interrupted(2)
    f.user_stopped(3)
    f.reply_started(3.2)
    f.interrupted(3.5)
    assert f.next_move(4, has_news=True, searching=True) == "announce"
