"""Mac opt-in: only the designated cloud scheduler may send recommendations."""

from pathlib import Path

CLOUD_ONLY_STATUS = "cloud_owns_recommendations"


def marker_path() -> Path:
    # Same per-user marker as install_evening_report_launchagent.sh. It contains
    # no account or credential data; do not create any directories on read.
    return Path.home() / "Library" / "LaunchAgents" / ".asharelab-cloud-recommendations"


def cloud_owns_recommendations() -> bool:
    try:
        marker_path().lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True  # Unknown state, including permissions: never start a second writer.
    return True  # Even a malformed or dangling marker is a stop, not permission.
