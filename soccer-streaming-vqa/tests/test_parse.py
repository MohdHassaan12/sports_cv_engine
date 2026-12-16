from ssvqa.data import Question
from ssvqa.parse import GameTime, parse_game_time, parse_question


def mk(text, sub, opts=("a", "b", "c", "d")):
    return Question("s", "q", 0, text, [{"id": f"o{i+1}", "text": t} for i, t in enumerate(opts)],
                    sub, "dim1", "v.mkv", 1)


def test_game_time_formats():
    assert parse_game_time("First half, 03:22") == GameTime(1, 202)
    assert parse_game_time("approximately 16:06 in the second half") == GameTime(2, 966)


def test_count():
    p = parse_question(mk("In the past 20 minutes, how many free kicks has Chelsea taken?", "counting"))
    assert (p.kind, p.event, p.subject, p.window_min, p.role) == ("count", "free_kick", "Chelsea", 20, "taken")
    p = parse_question(mk("Over the whole match so far, how many shots has Jesse Lingard taken?", "counting"))
    assert p.window_min is None and p.subject == "Jesse Lingard"


def test_recall_time():
    q = mk("Looking back, when did Cameron Borthwick-Jackson last take a corner?", "recall_event_time",
           ("First half, 03:22", "First half, 03:11", "First half, 03:03", "First half, 02:54"))
    p = parse_question(q)
    assert (p.kind, p.event, p.subject, p.order) == ("recall_time", "corner", "Cameron Borthwick-Jackson", "last")
    assert p.option_times[0] == GameTime(1, 202)
    p = parse_question(mk("Looking back, when was Manchester United's first awarded corner taken?", "recall_event_time",
                          ("First half, 03:11",) * 4))
    assert p.subject == "Manchester United" and p.order == "first"


def test_recall_player_and_now():
    p = parse_question(mk("Who was substituted on at second half, 08:39?", "recall_event_player"))
    assert (p.kind, p.event, p.ref_time) == ("recall_player", "sub_on", GameTime(2, 519))
    assert parse_question(mk("Which team is taking the corner now?", "event_team")).kind == "now_team"
    assert parse_question(mk("Who was called offside?", "event_player")).event == "offside"
