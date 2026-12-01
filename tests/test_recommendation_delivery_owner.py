"""Synthetic tests for Mac hand-off; never use real launchd, keys or HTTP."""

from datetime import datetime

import pytest

from ashare_lab.cli import evening_digest, evening_report, preopen_deadline, scheduled_tick
from ashare_lab.services import recommendation_delivery_owner as owner


def test_marker_does_not_create_state_and_fails_closed_if_malformed(tmp_path, monkeypatch):
    path = tmp_path / ".asharelab-cloud-recommendations"
    monkeypatch.setattr(owner, "marker_path", lambda: path)
    assert not owner.cloud_owns_recommendations() and not path.exists()
    path.symlink_to(tmp_path / "missing")
    assert owner.cloud_owns_recommendations()


def test_cloud_only_suppresses_legacy_jobs_and_manual_send_but_preserves_pnl_sync(tmp_path, monkeypatch):
    marker = tmp_path / ".asharelab-cloud-recommendations"
    marker.mkdir()
    monkeypatch.setattr(owner, "marker_path", lambda: marker)
    root = tmp_path / "claims"

    def forbidden(*args, **kwargs):
        pytest.fail("cloud-only mode must stop before touching local credentials, state, or sender")

    for job, hour, minute in [("evening-report", 8, 20), ("preopen-deadline", 8, 58),
                              ("evening-report", 21, 0), ("preopen-deadline", 21, 0)]:
        instant = datetime(2026, 11, 30, hour, minute, tzinfo=scheduled_tick.SHANGHAI)
        assert scheduled_tick.dispatch(job, state_root=root, clock=lambda now=instant: now, execute=forbidden) == 0
    monkeypatch.setattr(evening_digest, "application_data_dir", forbidden)
    monkeypatch.setattr(preopen_deadline, "application_data_dir", forbidden)
    monkeypatch.setattr(evening_digest, "load_serverchan_sendkey", forbidden)
    for flags in ([], ["--send-now"]):
        assert evening_report.main(flags) == 0
        assert evening_digest.main(flags) == 0
    assert evening_digest.run_evening_digest(send_now=True).event["status"] == owner.CLOUD_ONLY_STATUS
    assert not evening_digest.send_evening_digest(None).any_accepted
    assert evening_digest.send_serverchan_digest(None) is False
    for flags in ([], ["--notice-child"]):
        assert preopen_deadline.main(flags) == 0
    assert not root.exists()

    called = []
    for job, hour, minute in [("holding-pnl", 15, 35), ("daily-sync", 20, 20)]:
        instant = datetime(2026, 11, 30, hour, minute, tzinfo=scheduled_tick.SHANGHAI)
        assert scheduled_tick.dispatch(job, state_root=root, clock=lambda now=instant: now,
                                       execute=lambda _, args: called.append(args[-1])) == 0
    assert called == [scheduled_tick.JOB_MODULES[job] for job in ("holding-pnl", "daily-sync")]


def test_cutover_during_channel_setup_stops_before_provider_submission(tmp_path, monkeypatch):
    marker = tmp_path / ".asharelab-cloud-recommendations"
    monkeypatch.setattr(owner, "marker_path", lambda: marker)
    monkeypatch.setenv("ASHARE_EVENING_NOTIFICATION_CHANNELS", "serverchan")

    def fake_loader():
        marker.mkdir()
        return "fake-local-test"

    class FakeChannel:
        channel_name = "serverchan"

        def __init__(self, _credential): pass

        def send(self, _message):
            pytest.fail("the mode must be rechecked after channel setup")

    monkeypatch.setattr(evening_digest, "load_serverchan_sendkey", fake_loader)
    monkeypatch.setattr(evening_digest, "ServerChanNotificationChannel", FakeChannel)
    monkeypatch.setattr(evening_digest, "_message_for_channel", lambda *_, **_kw: object())
    assert not evening_digest.send_evening_digest(None).any_accepted
    assert marker.is_dir()
