"""iTunes artwork picker, without hitting the network."""

from src.artwork import _pick, upscale


def test_upscale_asks_for_a_poster_sized_thumb():
    url = "https://is1-ssl.mzstatic.com/image/thumb/Video/v4/ab/cd/100x100bb.jpg"
    assert "600x900bb" in upscale(url)


def test_pick_prefers_an_exact_title_and_year():
    payload = {
        "results": [
            {
                "trackName": "Iron Man 2",
                "releaseDate": "2010-05-07T07:00:00Z",
                "artworkUrl100": "https://example.com/2-100x100bb.jpg",
            },
            {
                "trackName": "Iron Man",
                "releaseDate": "2008-05-02T07:00:00Z",
                "artworkUrl100": "https://example.com/1-100x100bb.jpg",
            },
        ]
    }
    url = _pick(payload, "Iron Man", 2008)
    assert url.endswith("1-600x900bb.jpg")
