"""Tests for the LRCLIB metadata provider."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientError
from music_assistant_models.errors import MusicAssistantError
from music_assistant_models.media_items import Artist, Track
from music_assistant_models.unique_list import UniqueList

from music_assistant.helpers.throttle_retry import ThrottlerManager
from music_assistant.providers.lrclib import SUPPORTED_FEATURES, LrclibProvider


@pytest.fixture
def provider() -> LrclibProvider:
    """Return an LrclibProvider with mocked dependencies and a cold cache."""
    mass = AsyncMock()
    mass.http_session = MagicMock()
    # force a cache miss so the wrapped fetch always runs, and swallow the store task
    mass.cache.get_with_freshness = AsyncMock(return_value=(None, False, False))
    mass.create_task = MagicMock(side_effect=lambda coro, **_: coro.close())
    manifest = MagicMock()
    manifest.domain = "lrclib"
    config = MagicMock()
    config.get_value.return_value = "GLOBAL"
    prov = LrclibProvider(mass, manifest, config, SUPPORTED_FEATURES)
    prov.api_url = "https://lrclib.net/api"
    # retry_attempts=1 keeps the transient-error test fast (no backoff sleeps)
    prov.throttler = ThrottlerManager(rate_limit=1, period=1, retry_attempts=1)
    return prov


def _response_cm(*, response: MagicMock | None = None, exc: Exception | None = None) -> MagicMock:
    """Build a fake async context manager mimicking aiohttp's session.get()."""
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=response, side_effect=exc)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


async def test_get_data_returns_none_when_not_found(provider: LrclibProvider) -> None:
    """A 404 means there are genuinely no lyrics, so None is returned (and cached)."""
    response = MagicMock()
    response.status = 404
    response.raise_for_status = MagicMock()
    provider.mass.http_session.get = MagicMock(  # type: ignore[method-assign]
        return_value=_response_cm(response=response)
    )

    assert await provider._get_data(track_name="Song", artist_name="Artist") is None


async def test_get_data_propagates_transient_error(provider: LrclibProvider) -> None:
    """A network failure surfaces as a MusicAssistantError instead of being cached as 'no lyrics'."""
    provider.mass.http_session.get = MagicMock(  # type: ignore[method-assign]
        return_value=_response_cm(exc=ClientError("network down"))
    )

    with pytest.raises(MusicAssistantError):
        await provider._get_data(track_name="Song", artist_name="Artist")


def _track(duration: int = 0) -> Track:
    """Build a minimal track for lyrics lookups."""
    return Track(
        item_id="1",
        provider="radio",
        name="Song",
        provider_mappings=set(),
        duration=duration,
        artists=UniqueList(
            [Artist(item_id="1", provider="radio", name="Artist", provider_mappings=set())]
        ),
    )


async def test_track_with_duration_uses_get_endpoint(provider: LrclibProvider) -> None:
    """A track with a known duration is matched through the exact /get endpoint."""
    provider._get_data = AsyncMock(return_value={"syncedLyrics": "[00:10.00] line"})  # type: ignore[method-assign]
    provider._search_data = AsyncMock()  # type: ignore[method-assign]

    metadata = await provider.get_track_metadata(_track(duration=200))

    assert metadata is not None
    assert metadata.lrc_lyrics == "[00:10.00] line"
    provider._get_data.assert_called_once()
    provider._search_data.assert_not_called()


async def test_track_without_duration_falls_back_to_search(provider: LrclibProvider) -> None:
    """A track without duration (e.g. radio stream metadata) uses the name-based search."""
    provider._get_data = AsyncMock()  # type: ignore[method-assign]
    provider._search_data = AsyncMock(return_value={"syncedLyrics": "[00:10.00] line"})  # type: ignore[method-assign]

    metadata = await provider.get_track_metadata(_track())

    assert metadata is not None
    assert metadata.lrc_lyrics == "[00:10.00] line"
    provider._get_data.assert_not_called()
    provider._search_data.assert_called_once_with(track_name="Song", artist_name="Artist")


async def test_search_data_prefers_synced_match(provider: LrclibProvider) -> None:
    """The first search result carrying synchronized lyrics wins over earlier plain ones."""
    response = MagicMock()
    response.status = 200
    response.raise_for_status = MagicMock()
    response.json = AsyncMock(
        return_value=[
            {"plainLyrics": "plain only"},
            {"plainLyrics": "plain", "syncedLyrics": "[00:10.00] line"},
        ]
    )
    provider.mass.http_session.get = MagicMock(  # type: ignore[method-assign]
        return_value=_response_cm(response=response)
    )

    result = await provider._search_data(track_name="Song", artist_name="Artist")

    assert result is not None
    assert result["syncedLyrics"] == "[00:10.00] line"


async def test_search_data_settles_for_first_match(provider: LrclibProvider) -> None:
    """Without any synchronized result the overall first match is returned."""
    response = MagicMock()
    response.status = 200
    response.raise_for_status = MagicMock()
    response.json = AsyncMock(return_value=[{"plainLyrics": "first"}, {"plainLyrics": "second"}])
    provider.mass.http_session.get = MagicMock(  # type: ignore[method-assign]
        return_value=_response_cm(response=response)
    )

    result = await provider._search_data(track_name="Song", artist_name="Artist")

    assert result is not None
    assert result["plainLyrics"] == "first"
