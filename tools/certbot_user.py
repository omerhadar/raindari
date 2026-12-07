r"""Run certbot as a normal Windows user.

Certbot refuses to run without admin rights on Windows because its default folders
(C:\Certbot) need them. We always pass folders inside this project, so:
- the admin check is skipped instead of running anything as administrator;
- files certbot creates give the current user full control (certbot normally only grants
  that to SYSTEM and Administrators, so a normal user can't write the files it just made).
  Nobody else gains access: the files stay limited to you, SYSTEM and Administrators.
"""
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*DSA.*")

from certbot.compat import filesystem, misc  # noqa: E402

misc.raise_for_non_administrative_windows_rights = lambda: None

_orig_dacl = filesystem._generate_dacl


def _dacl_with_owner_full_control(user_sid, mode, mask=None):
    if mask:
        mode = mode & (0o777 - mask)
    return _orig_dacl(user_sid, mode | 0o700, None)


filesystem._generate_dacl = _dacl_with_owner_full_control

from certbot.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
