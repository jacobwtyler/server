"""Tests for the RadioArtworkMixin helpers on MetaDataController."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from music_assistant_models.enums import ImageType, MediaType
from music_assistant_models.media_items import (
    Artist,
    AudioFormat,
    ItemMapping,
    MediaItemImage,
    MediaItemMetadata,
)
from music_assistant_models.streamdetails import StreamDetails, StreamMetadata
from music_assistant_models.unique_list import UniqueList

from music_assistant.controllers.metadata import MetaDataController
from music_assistant.controllers.metadata.constants import (
    CONF_ENABLE_RADIO_LYRICS_LOOKUP,
    CONF_ENABLE_RADIO_METADATA_LOOKUP,
)
from music_assistant.helpers.lyrics import normalize_lrc_lyrics
from music_assistant.providers.musicbrainz import MusicBrainzReleaseGroup


def _artist(name: str) -> Artist | ItemMapping:
    """Build a minimal artist ItemMapping with the given name."""
    return ItemMapping(item_id=name, provider="library", name=name)


def _release_group(title: str) -> MusicBrainzReleaseGroup:
    """Build a minimal release group with the given title."""
    return MusicBrainzReleaseGroup(id=title, title=title)


def _controller() -> MetaDataController:
    """Create a bare MetaDataController without running __init__."""
    return MetaDataController.__new__(MetaDataController)


def _lyrics_controller() -> MetaDataController:
    """Create a bare MetaDataController with a mocked mass for stream lyrics lookups."""
    ctrl = _controller()
    ctrl.domain = "metadata"
    ctrl.mass = MagicMock()
    ctrl.mass.config.get_raw_core_config_value.return_value = True
    ctrl.mass.cache.get = AsyncMock(return_value=None)
    ctrl.mass.cache.set = AsyncMock()
    ctrl._get_track_lyrics = AsyncMock(return_value=(None, None))
    return ctrl


def _disable_option(ctrl: MetaDataController, option: str) -> None:
    """Disable the given config option on the mocked config."""
    ctrl.mass.config.get_raw_core_config_value.side_effect = lambda _domain, key, _default: (
        key != option
    )


def _set_stream_item(
    ctrl: MetaDataController,
    artist: str | None = "Billy Squier",
    title: str = "The Stroke",
    **metadata_kwargs: object,
) -> None:
    """Install a playing stream item with the given metadata on the mocked queue."""
    streamdetails = StreamDetails(
        provider="radio",
        item_id="1",
        audio_format=AudioFormat(),
        media_type=MediaType.RADIO,
        queue_id="queue1",
    )
    streamdetails.stream_metadata = StreamMetadata(title=title, artist=artist, **metadata_kwargs)
    queue = MagicMock()
    queue.current_item.streamdetails = streamdetails
    ctrl.mass.player_queues.get.return_value = queue


class TestNormalizeRadioArtistName:
    """`normalize_radio_artist_name` flips "Last, First" while sparing edge cases."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Squier, Billy", "Billy Squier"),
            ("Beatles, The", "The Beatles"),
            ("Billy Joel", "Billy Joel"),
            ("Billy_Squier", "Billy Squier"),
            ("Lipps, Inc.", "Lipps, Inc."),
            ("Portugal, The Man", "Portugal, The Man"),
            ("Crosby, Stills & Nash", "Crosby, Stills & Nash"),
            ("Crosby, Stills and Nash", "Crosby, Stills and Nash"),
            ("hello, goodbye", "hello, goodbye"),
        ],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        """Each raw radio artist string normalizes to the expected display form."""
        assert MetaDataController.normalize_radio_artist_name(raw) == expected


class TestMatchArtistName:
    """`_match_artist_name` matches names directly and across "The" prefix variants."""

    def test_exact_match(self) -> None:
        """An exact name matches."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Billy Squier", [_artist("Billy Squier")]) is True

    def test_the_prefix_on_library_artist(self) -> None:
        """A search without "The" matches a library artist that carries the prefix."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Beatles", [_artist("The Beatles")]) is True

    def test_no_match(self) -> None:
        """Unrelated names do not match."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Madonna", [_artist("Prince")]) is False

    def test_empty_artist_list(self) -> None:
        """No artists means no match."""
        ctrl = _controller()
        assert ctrl._match_artist_name("Anyone", []) is False


class TestGetThumbImage:
    """`_get_thumb_image` extracts only the THUMB image from metadata."""

    def test_returns_only_thumb(self) -> None:
        """A THUMB image is returned in isolation, dropping other image types."""
        ctrl = _controller()
        thumb = MediaItemImage(type=ImageType.THUMB, path="thumb.jpg", provider="theaudiodb")
        fanart = MediaItemImage(type=ImageType.FANART, path="fanart.jpg", provider="theaudiodb")
        metadata = MediaItemMetadata(images=UniqueList([fanart, thumb]))
        result = ctrl._get_thumb_image(metadata)
        assert result is not None
        assert result.images is not None
        assert list(result.images) == [thumb]

    def test_returns_none_without_thumb(self) -> None:
        """Metadata with only non-THUMB images yields None."""
        ctrl = _controller()
        fanart = MediaItemImage(type=ImageType.FANART, path="fanart.jpg", provider="theaudiodb")
        metadata = MediaItemMetadata(images=UniqueList([fanart]))
        assert ctrl._get_thumb_image(metadata) is None

    def test_returns_none_without_images(self) -> None:
        """Metadata without any images yields None."""
        ctrl = _controller()
        assert ctrl._get_thumb_image(MediaItemMetadata()) is None


class TestPrioritizeReleaseGroups:
    """`_prioritize_release_groups` floats announced-album matches to the front."""

    def test_matching_album_moves_first(self) -> None:
        """The release group whose title matches the announced album sorts first."""
        groups = [_release_group("Some Album"), _release_group("Greatest Hits")]
        result = MetaDataController._prioritize_release_groups(groups, "Greatest Hits")
        assert [rg.title for rg in result] == ["Greatest Hits", "Some Album"]

    def test_announced_substring_of_title_matches(self) -> None:
        """A shorter announced album still matches a longer release-group title."""
        groups = [_release_group("Some Album"), _release_group("Greatest Hits Vol. 1")]
        result = MetaDataController._prioritize_release_groups(groups, "Greatest Hits")
        assert result[0].title == "Greatest Hits Vol. 1"

    def test_title_substring_of_announced_matches(self) -> None:
        """A shorter release-group title still matches a longer announced album."""
        groups = [_release_group("Live in Tokyo"), _release_group("Hits")]
        result = MetaDataController._prioritize_release_groups(groups, "Greatest Hits")
        assert result[0].title == "Hits"

    def test_no_match_preserves_order(self) -> None:
        """Without any album match the original order is kept (stable sort)."""
        groups = [_release_group("First"), _release_group("Second")]
        result = MetaDataController._prioritize_release_groups(groups, "Unrelated")
        assert [rg.title for rg in result] == ["First", "Second"]

    def test_single_group_returned_unchanged(self) -> None:
        """A list with fewer than two groups short-circuits and is returned as-is."""
        groups = [_release_group("Only One")]
        result = MetaDataController._prioritize_release_groups(groups, "Only One")
        assert result is groups

    def test_album_normalizing_to_empty_returns_unchanged(self) -> None:
        """An album name that normalizes to an empty string leaves the order untouched."""
        groups = [_release_group("First"), _release_group("Second")]
        result = MetaDataController._prioritize_release_groups(groups, "!!!")
        assert result is groups


class TestGetStreamLyrics:
    """`get_stream_lyrics` serves lyrics for the stream currently playing on a queue."""

    async def test_lyrics_option_disabled_skips_lookup(self) -> None:
        """No lookup runs when the radio lyrics option is disabled."""
        ctrl = _lyrics_controller()
        _set_stream_item(ctrl)
        _disable_option(ctrl, CONF_ENABLE_RADIO_LYRICS_LOOKUP)
        assert await ctrl.get_stream_lyrics("queue1") == (None, None)
        ctrl._get_track_lyrics.assert_not_called()

    async def test_metadata_option_disabled_skips_lookup(self) -> None:
        """The radio metadata lookup option acts as master switch for the lyrics lookup."""
        ctrl = _lyrics_controller()
        _set_stream_item(ctrl)
        _disable_option(ctrl, CONF_ENABLE_RADIO_METADATA_LOOKUP)
        assert await ctrl.get_stream_lyrics("queue1") == (None, None)
        ctrl._get_track_lyrics.assert_not_called()

    async def test_unknown_queue_skips_lookup(self) -> None:
        """No lookup runs when the queue is unknown or has no stream item."""
        ctrl = _lyrics_controller()
        ctrl.mass.player_queues.get.return_value = None
        assert await ctrl.get_stream_lyrics("queue1") == (None, None)
        ctrl._get_track_lyrics.assert_not_called()

    async def test_missing_artist_skips_lookup(self) -> None:
        """No lookup runs without artist information in the stream metadata."""
        ctrl = _lyrics_controller()
        _set_stream_item(ctrl, artist=None)
        assert await ctrl.get_stream_lyrics("queue1") == (None, None)
        ctrl._get_track_lyrics.assert_not_called()

    async def test_ad_phrase_skips_lookup(self) -> None:
        """No lookup runs when the artist looks like an ad/promo insert."""
        ctrl = _lyrics_controller()
        _set_stream_item(ctrl, artist="Advert Break")
        assert await ctrl.get_stream_lyrics("queue1") == (None, None)
        ctrl._get_track_lyrics.assert_not_called()

    async def test_cached_lyrics_skip_lookup(self) -> None:
        """A cached result is served without querying the lyrics providers again."""
        ctrl = _lyrics_controller()
        _set_stream_item(ctrl)
        ctrl.mass.cache.get = AsyncMock(return_value=["Now everybody", "[00:10.00] Now everybody"])
        assert await ctrl.get_stream_lyrics("queue1") == (
            "Now everybody",
            "[00:10.00] Now everybody",
        )
        ctrl._get_track_lyrics.assert_not_called()

    async def test_cached_miss_skips_lookup(self) -> None:
        """A cached miss is served without querying the lyrics providers again."""
        ctrl = _lyrics_controller()
        _set_stream_item(ctrl)
        ctrl.mass.cache.get = AsyncMock(return_value="")
        assert await ctrl.get_stream_lyrics("queue1") == (None, None)
        ctrl._get_track_lyrics.assert_not_called()
        ctrl.mass.cache.set.assert_not_called()

    async def test_lyrics_found_returned_and_cached(self) -> None:
        """Found lyrics are returned (LRC normalized) and cached for the next spin."""
        ctrl = _lyrics_controller()
        raw_lrc = "[00:10.00]Now everybody"
        ctrl._get_track_lyrics = AsyncMock(return_value=("Now everybody", raw_lrc))
        _set_stream_item(ctrl, album="Don't Say No", duration=200)
        lyrics, lrc_lyrics = await ctrl.get_stream_lyrics("queue1")
        assert lyrics == "Now everybody"
        assert lrc_lyrics == normalize_lrc_lyrics(raw_lrc)
        temp_track = ctrl._get_track_lyrics.call_args[0][0]
        assert temp_track.name == "The Stroke"
        assert temp_track.artists[0].name == "Billy Squier"
        assert temp_track.album is not None
        assert temp_track.album.name == "Don't Say No"
        assert temp_track.duration == 200
        assert ctrl.mass.cache.set.call_args.kwargs["data"] == [lyrics, lrc_lyrics]

    async def test_multi_artist_uses_first_artist(self) -> None:
        """Only the first artist of a multi-artist string is used for the lookup."""
        ctrl = _lyrics_controller()
        ctrl._get_track_lyrics = AsyncMock(return_value=("some lyrics", None))
        _set_stream_item(ctrl, artist="Billy Squier / Freddie Mercury")
        await ctrl.get_stream_lyrics("queue1")
        temp_track = ctrl._get_track_lyrics.call_args[0][0]
        assert temp_track.artists[0].name == "Billy Squier"

    async def test_no_lyrics_found_caches_miss(self) -> None:
        """A lookup without result caches a miss so the providers are not hammered."""
        ctrl = _lyrics_controller()
        _set_stream_item(ctrl)
        assert await ctrl.get_stream_lyrics("queue1") == (None, None)
        ctrl._get_track_lyrics.assert_called_once()
        assert ctrl.mass.cache.set.call_args.kwargs["data"] == ""
