"""Tests for WiiM player provider."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from music_assistant_models.enums import PlaybackState, PlayerFeature
from wiim import PlayingStatus
from wiim.exceptions import WiimDeviceException, WiimInvalidDataException, WiimRequestException

from music_assistant.models.player import PlayerMedia
from music_assistant.providers.wiim.constants import SOURCE_DLNA, SOURCE_NETWORK
from music_assistant.providers.wiim.player import SDK_TO_MA_STATE, WiimPlayer


@pytest.fixture
def mock_wiim_device() -> MagicMock:
    """Create a mock WiimDevice."""
    device = MagicMock()
    device.name = "Test WiiM Pro"
    device.udn = "uuid:test-wiim-001"
    device.available = True
    device.volume = 50
    device.is_muted = False
    device.playing_status = None
    device.play_mode = None
    device.current_media = None
    device.model_name = "WiiM Pro"
    device.manufacturer = "Linkplay"
    device.firmware_version = "4.8.1"
    device.ip_address = "192.168.1.100"
    device.supports_http_api = True
    device.supported_input_modes = ("Network", "Bluetooth", "Line In", "Optical In")
    device.async_play = AsyncMock()
    device.async_pause = AsyncMock()
    device.async_stop = AsyncMock()
    device.async_set_volume = AsyncMock()
    device.async_set_mute = AsyncMock()
    device.async_set_play_mode = AsyncMock()
    device.sync_device_duration_and_position = AsyncMock()
    device.disconnect = AsyncMock()
    device.ensure_subscriptions = AsyncMock()
    device.general_event_callback = None
    device.rendering_control_event_callback = None
    device.av_transport_event_callback = None
    device.play_queue_event_callback = None
    return device


@pytest.fixture
def mock_controller() -> MagicMock:
    """Create a mock WiimController."""
    controller = MagicMock()
    snapshot = MagicMock()
    snapshot.role = "standalone"
    snapshot.leader_udn = "uuid:test-wiim-001"
    snapshot.member_udns = ("uuid:test-wiim-001",)
    controller.get_group_snapshot.return_value = snapshot
    controller.get_group_members.return_value = []
    controller.get_device.return_value = MagicMock()
    controller.async_join_group = AsyncMock()
    controller.async_ungroup_device = AsyncMock()
    return controller


@pytest.fixture
def mock_provider(mock_controller: MagicMock) -> MagicMock:
    """Create a mock WiimProvider."""
    provider = MagicMock()
    provider.wiim_controller = mock_controller
    provider.instance_id = "wiim_test"
    provider.domain = "wiim"
    provider.manifest = MagicMock()
    provider.manifest.domain = "wiim"
    provider.mass = MagicMock()
    provider.mass.players = MagicMock()

    config = MagicMock()
    config.name = None
    config.default_name = "Test WiiM Pro"
    config.enabled = True
    config.player_type = None
    config.get_value = MagicMock(return_value=None)
    provider.mass.config.get_base_player_config.return_value = config
    return provider


class TestSDKStateMapping:
    """Test SDK to MA state mapping."""

    def test_playing_maps_to_playing(self) -> None:
        """PLAYING should map to PlaybackState.PLAYING."""
        assert SDK_TO_MA_STATE[PlayingStatus.PLAYING] == PlaybackState.PLAYING

    def test_paused_maps_to_paused(self) -> None:
        """PAUSED should map to PlaybackState.PAUSED."""
        assert SDK_TO_MA_STATE[PlayingStatus.PAUSED] == PlaybackState.PAUSED

    def test_stopped_maps_to_idle(self) -> None:
        """STOPPED should map to PlaybackState.IDLE."""
        assert SDK_TO_MA_STATE[PlayingStatus.STOPPED] == PlaybackState.IDLE

    def test_loading_maps_to_playing(self) -> None:
        """LOADING should map to PlaybackState.PLAYING."""
        assert SDK_TO_MA_STATE[PlayingStatus.LOADING] == PlaybackState.PLAYING

    def test_all_sdk_states_mapped(self) -> None:
        """All non-UNKNOWN SDK states should have a mapping."""
        for status in PlayingStatus:
            if status != PlayingStatus.UNKNOWN:
                assert status in SDK_TO_MA_STATE, f"{status} not mapped"


class TestFalsePlayingFilter:
    """A uri-less PLAYING report in network mode must not become PLAYING state."""

    def _make_player(self, provider: MagicMock, device: MagicMock) -> WiimPlayer:
        player = WiimPlayer(provider=provider, player_id="uuid:test", device=device)
        player.update_state = MagicMock()  # type: ignore[misc,method-assign]
        return player

    def test_false_playing_ack_is_suppressed(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """
        The transient PLAYING ack without media loaded must keep the previous state.

        The device acks (group) transport commands with a short false PLAYING
        report before any track is loaded; propagating it causes a
        PLAYING->IDLE->PLAYING flicker downstream.
        """
        mock_wiim_device.play_mode = SOURCE_NETWORK
        mock_wiim_device.current_media = None
        mock_wiim_device.playing_status = PlayingStatus.PLAYING
        player = self._make_player(mock_provider, mock_wiim_device)
        player._attr_playback_state = PlaybackState.IDLE

        player._update_ma_state_from_sdk_cache()

        assert player._attr_playback_state == PlaybackState.IDLE

    def test_loading_without_uri_is_suppressed(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """LOADING maps to PLAYING and gets the same uri-less filter."""
        mock_wiim_device.play_mode = SOURCE_NETWORK
        mock_wiim_device.current_media = None
        mock_wiim_device.playing_status = PlayingStatus.LOADING
        player = self._make_player(mock_provider, mock_wiim_device)
        player._attr_playback_state = PlaybackState.IDLE

        player._update_ma_state_from_sdk_cache()

        assert player._attr_playback_state == PlaybackState.IDLE

    def test_playing_kept_when_uri_drops_mid_playback(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """The filter keeps the previous state; it never forces a playing player idle."""
        mock_wiim_device.play_mode = SOURCE_NETWORK
        mock_wiim_device.current_media = None
        mock_wiim_device.playing_status = PlayingStatus.PLAYING
        player = self._make_player(mock_provider, mock_wiim_device)
        player._attr_playback_state = PlaybackState.PLAYING

        player._update_ma_state_from_sdk_cache()

        assert player._attr_playback_state == PlaybackState.PLAYING

    def test_playing_accepted_once_uri_present(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """A PLAYING report with media loaded is a real start and passes through."""
        media = MagicMock()
        media.uri = "http://192.168.1.80:8097/single/abc/queue/item/uuid:test.flac"
        mock_wiim_device.play_mode = SOURCE_NETWORK
        mock_wiim_device.current_media = media
        mock_wiim_device.playing_status = PlayingStatus.PLAYING
        player = self._make_player(mock_provider, mock_wiim_device)
        player._attr_playback_state = PlaybackState.IDLE

        player._update_ma_state_from_sdk_cache()

        assert player._attr_playback_state == PlaybackState.PLAYING

    def test_external_input_playing_without_uri_accepted(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """External inputs legitimately play without a URI and must not be filtered."""
        mock_wiim_device.play_mode = "Line In"
        mock_wiim_device.current_media = None
        mock_wiim_device.playing_status = PlayingStatus.PLAYING
        player = self._make_player(mock_provider, mock_wiim_device)
        player._attr_playback_state = PlaybackState.IDLE

        player._update_ma_state_from_sdk_cache()

        assert player._attr_playback_state == PlaybackState.PLAYING

    def test_unknown_play_mode_trusts_device(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Without a known play mode the device report is trusted (no suppression)."""
        mock_wiim_device.play_mode = None
        mock_wiim_device.current_media = None
        mock_wiim_device.playing_status = PlayingStatus.PLAYING
        player = self._make_player(mock_provider, mock_wiim_device)
        player._attr_playback_state = PlaybackState.IDLE

        player._update_ma_state_from_sdk_cache()

        assert player._attr_playback_state == PlaybackState.PLAYING

    def test_stopped_report_unaffected(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """The filter only guards PLAYING-mapped reports; STOPPED passes through."""
        mock_wiim_device.play_mode = SOURCE_NETWORK
        mock_wiim_device.current_media = None
        mock_wiim_device.playing_status = PlayingStatus.STOPPED
        player = self._make_player(mock_provider, mock_wiim_device)
        player._attr_playback_state = PlaybackState.PLAYING

        player._update_ma_state_from_sdk_cache()

        assert player._attr_playback_state == PlaybackState.IDLE


class TestSupportedFeatures:
    """Test that required features are declared."""

    def test_play_media_in_features(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """PLAY_MEDIA should be in supported features."""
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        assert PlayerFeature.PLAY_MEDIA in player._attr_supported_features

    def test_volume_features(self, mock_provider: MagicMock, mock_wiim_device: MagicMock) -> None:
        """VOLUME_SET and VOLUME_MUTE should be in supported features."""
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        assert PlayerFeature.VOLUME_SET in player._attr_supported_features
        assert PlayerFeature.VOLUME_MUTE in player._attr_supported_features

    def test_select_source_in_features(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """SELECT_SOURCE should be in supported features."""
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        assert PlayerFeature.SELECT_SOURCE in player._attr_supported_features


class TestSourceList:
    """Test dynamic source list construction."""

    @pytest.mark.asyncio
    async def test_setup_adds_device_input_modes(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """setup() should add sources for device-supported input modes."""
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        await player.setup()
        source_ids = [s.id for s in player._attr_source_list]
        assert "bluetooth" in source_ids
        assert "line_in" in source_ids
        assert "optical" in source_ids

    @pytest.mark.asyncio
    async def test_setup_adds_passive_sources(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """setup() should add passive sources (AirPlay, Spotify)."""
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        await player.setup()
        source_ids = [s.id for s in player._attr_source_list]
        assert "airplay" in source_ids
        assert "spotify" in source_ids

    @pytest.mark.asyncio
    async def test_setup_skips_unknown_input_modes(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """setup() should skip input modes not in INPUT_MODE_SOURCES."""
        mock_wiim_device.supported_input_modes = ("Network", "FutureMode")
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        await player.setup()
        source_ids = [s.id for s in player._attr_source_list]
        assert "futuremode" not in source_ids


class TestThirdPartyDlnaSource:
    """Third-party DLNA playback (raw mode 2) must surface as the dlna source."""

    def _make_player(self, provider: MagicMock, device: MagicMock) -> WiimPlayer:
        player = WiimPlayer(provider=provider, player_id="uuid:test", device=device)
        player.update_state = MagicMock()  # type: ignore[misc,method-assign]
        return player

    def _set_external_playback(self, device: MagicMock) -> None:
        media = MagicMock()
        media.uri = "http://10.0.0.5:49152/vinyl.flac"
        media.title = None
        media.artist = None
        media.album = None
        media.image_url = None
        media.duration = None
        device.play_mode = SOURCE_NETWORK
        device.current_media = media
        device.playing_status = PlayingStatus.PLAYING

    def test_third_party_dlna_sets_dlna_source(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """The stale MA queue item must not win while an external push is active."""
        self._set_external_playback(mock_wiim_device)
        player = self._make_player(mock_provider, mock_wiim_device)
        player._third_party_dlna_active = True
        # the MA queue still holds its last (stale) item
        assert mock_provider.mass.player_queues.get(player.player_id).current_item

        player._update_ma_state_from_sdk_cache()

        assert player._attr_active_source == SOURCE_DLNA

    def test_third_party_media_preferred(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """The fetched getMetaInfo metadata wins over the device DIDL metadata."""
        self._set_external_playback(mock_wiim_device)
        player = self._make_player(mock_provider, mock_wiim_device)
        player._third_party_dlna_active = True
        external_media = PlayerMedia(
            uri="http://10.0.0.5:49152/vinyl.flac",
            title="Vinyl Session",
            artist="Victrola Stream Pearl",
            source_id=SOURCE_DLNA,
        )
        player._third_party_media = external_media

        player._update_ma_state_from_sdk_cache()

        assert player._attr_current_media is external_media

    def test_ma_playlist_mode_keeps_queue_source(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Without the third-party flag (mode 10-19) the MA queue stays active."""
        self._set_external_playback(mock_wiim_device)
        player = self._make_player(mock_provider, mock_wiim_device)

        player._update_ma_state_from_sdk_cache()

        assert player._attr_active_source == player.player_id

    @pytest.mark.asyncio
    async def test_refresh_detects_mode_2(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Raw mode 2 with an external URI sets the flag and fetches metadata."""
        self._set_external_playback(mock_wiim_device)
        mock_provider.mass.streams.base_url = "http://192.168.1.80:8097"
        mock_wiim_device._http_request = AsyncMock(
            side_effect=[
                {"mode": "2"},
                {
                    "metaData": {
                        "title": "Vinyl Session",
                        "artist": "Victrola Stream Pearl",
                        "album": "",
                        "albumArtURI": "http://10.0.0.5:49152/art.jpg",
                    }
                },
            ]
        )
        player = self._make_player(mock_provider, mock_wiim_device)

        await player._refresh_third_party_dlna()

        assert player._third_party_dlna_active is True
        assert player._third_party_media is not None
        assert player._third_party_media.title == "Vinyl Session"
        assert player._third_party_media.artist == "Victrola Stream Pearl"

    @pytest.mark.asyncio
    async def test_refresh_ignores_own_stream_url(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """MA's own stream URL is never treated as an external push."""
        self._set_external_playback(mock_wiim_device)
        mock_provider.mass.streams.base_url = "http://192.168.1.80:8097"
        mock_wiim_device.current_media.uri = "http://192.168.1.80:8097/single/abc/uuid:test.flac"
        mock_wiim_device._http_request = AsyncMock(return_value={"mode": "2"})
        player = self._make_player(mock_provider, mock_wiim_device)

        await player._refresh_third_party_dlna()

        assert player._third_party_dlna_active is False
        assert player._third_party_media is None
        # short-circuits before issuing the raw-mode probe
        mock_wiim_device._http_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_refresh_clears_on_wiimu_mode(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Back on the wiimu playlist (mode 10-19) the flag and metadata clear."""
        self._set_external_playback(mock_wiim_device)
        mock_provider.mass.streams.base_url = "http://192.168.1.80:8097"
        mock_wiim_device._http_request = AsyncMock(return_value={"mode": "10"})
        player = self._make_player(mock_provider, mock_wiim_device)
        player._third_party_dlna_active = True
        player._third_party_media = PlayerMedia(uri="http://10.0.0.5:49152/vinyl.flac")

        await player._refresh_third_party_dlna()

        assert player._third_party_dlna_active is False
        assert player._third_party_media is None

    @pytest.mark.asyncio
    async def test_meta_info_unsupported_disables_further_fetches(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """A non-JSON getMetaInfo reply (old firmware) disables further attempts."""
        self._set_external_playback(mock_wiim_device)
        mock_provider.mass.streams.base_url = "http://192.168.1.80:8097"
        mock_wiim_device._http_request = AsyncMock(
            side_effect=[
                {"mode": "2"},
                WiimInvalidDataException("Invalid JSON response", data="unknown command"),
                {"mode": "2"},
            ]
        )
        player = self._make_player(mock_provider, mock_wiim_device)

        await player._refresh_third_party_dlna()

        assert player._third_party_dlna_active is True
        assert player._meta_info_unsupported is True

        await player._refresh_third_party_dlna()

        # the second refresh fetched the raw status only, not getMetaInfo
        assert mock_wiim_device._http_request.call_count == 3

    @pytest.mark.asyncio
    async def test_empty_meta_clears_previous_track(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Titleless metaData (mid track-transition) must drop the old metadata."""
        self._set_external_playback(mock_wiim_device)
        mock_provider.mass.streams.base_url = "http://192.168.1.80:8097"
        mock_wiim_device._http_request = AsyncMock(side_effect=[{"mode": "2"}, {"metaData": {}}])
        player = self._make_player(mock_provider, mock_wiim_device)
        player._third_party_media = PlayerMedia(
            uri="http://10.0.0.5:49152/old.flac", title="Old Track"
        )

        await player._refresh_third_party_dlna()

        assert player._third_party_dlna_active is True
        assert player._third_party_media is None

    @pytest.mark.asyncio
    async def test_ma_command_during_probe_is_not_overridden(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """State cleared by play_media/stop mid-probe must not be resurrected."""
        self._set_external_playback(mock_wiim_device)
        mock_provider.mass.streams.base_url = "http://192.168.1.80:8097"
        player = self._make_player(mock_provider, mock_wiim_device)

        async def status_request(_command: str) -> dict[str, str]:
            # simulate an MA playback command landing while the probe awaits
            player._third_party_generation += 1
            player._third_party_dlna_active = False
            player._third_party_media = None
            return {"mode": "2"}

        mock_wiim_device._http_request = AsyncMock(side_effect=status_request)

        await player._refresh_third_party_dlna()

        assert player._third_party_dlna_active is False
        assert player._third_party_media is None

    @pytest.mark.asyncio
    async def test_setup_adds_dlna_passive_source(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """setup() should add the passive dlna source."""
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        await player.setup()
        source_ids = [s.id for s in player._attr_source_list]
        assert SOURCE_DLNA in source_ids


class TestErrorHandling:
    """Test that command errors mark device unavailable."""

    @pytest.mark.asyncio
    async def test_play_error_refreshes_state(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Play command error should refresh state without marking unavailable."""
        mock_wiim_device.async_play.side_effect = WiimRequestException("timeout")
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        player.update_state = MagicMock()  # type: ignore[misc,method-assign]
        await player.play()
        assert player._attr_available is True
        player.update_state.assert_called()

    @pytest.mark.skip(
        reason="volume_set inlines the HTTP fix from wiim PR#18 and no longer calls "
        "async_set_volume; re-enable when wiim-sdk 0.1.5+ has been released"
    )
    @pytest.mark.asyncio
    async def test_volume_set_error_refreshes_state(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Volume set error should refresh state without marking unavailable."""
        mock_wiim_device.async_set_volume.side_effect = WiimDeviceException("disconnected")
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        player.update_state = MagicMock()  # type: ignore[misc,method-assign]
        await player.volume_set(50)
        assert player._attr_available is True
        player.update_state.assert_called()

    @pytest.mark.asyncio
    async def test_stop_error_refreshes_state(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Stop command error should refresh state without marking unavailable."""
        mock_wiim_device.async_stop.side_effect = WiimRequestException("connection lost")
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        player.update_state = MagicMock()  # type: ignore[misc,method-assign]
        await player.stop()
        assert player._attr_available is True
        player.update_state.assert_called()

    @pytest.mark.asyncio
    async def test_pause_error_refreshes_state(
        self, mock_provider: MagicMock, mock_wiim_device: MagicMock
    ) -> None:
        """Pause command error should refresh state without marking unavailable."""
        mock_wiim_device.async_pause.side_effect = WiimDeviceException("timeout")
        player = WiimPlayer(provider=mock_provider, player_id="uuid:test", device=mock_wiim_device)
        player.update_state = MagicMock()  # type: ignore[misc,method-assign]
        await player.pause()
        assert player._attr_available is True
        player.update_state.assert_called()
