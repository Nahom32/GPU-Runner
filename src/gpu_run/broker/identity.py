"""Caller identity from kernel peer credentials (spec section 6.1).

The broker never trusts a client to say who it is. The kernel reports the
connecting process's uid on a Unix-domain socket (``SO_PEERCRED`` on Linux,
``LOCAL_PEERCRED`` on macOS, which is supported for development only), and
group membership comes from the system group database on every lookup, so a
``usermod`` takes effect without restarting anything.
"""

from __future__ import annotations

import grp
import os
import pwd
import socket
import struct
import sys
from dataclasses import dataclass
from typing import Any

# macOS: <sys/un.h> SOL_LOCAL and LOCAL_PEERCRED; struct xucred begins with
# u_int cr_version, uid_t cr_uid.
_SOL_LOCAL = 0
_LOCAL_PEERCRED = 0x001
_XUCRED_SIZE = 76


class IdentityError(Exception):
    """Raised when the peer's credentials cannot be read."""


@dataclass(frozen=True)
class Identity:
    uid: int
    username: str
    groups: frozenset[str]

    def in_group(self, name: str) -> bool:
        return name in self.groups


def peer_uid(sock: Any) -> int:
    """The uid of the process on the other end of a connected Unix socket."""
    try:
        if sys.platform.startswith("linux"):
            fmt = "3i"  # struct ucred: pid, uid, gid
            data = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize(fmt))
            return struct.unpack(fmt, data)[1]
        if sys.platform == "darwin":
            data = sock.getsockopt(_SOL_LOCAL, _LOCAL_PEERCRED, _XUCRED_SIZE)
            return struct.unpack_from("II", data)[1]
    except OSError as exc:
        raise IdentityError(f"cannot read peer credentials: {exc}") from exc
    raise IdentityError(f"peer credentials are not supported on {sys.platform}")


def resolve(uid: int) -> Identity:
    """Look up a uid's name and groups now (never cached)."""
    try:
        entry = pwd.getpwuid(uid)
    except KeyError:
        return Identity(uid=uid, username=str(uid), groups=frozenset())
    names = set()
    for gid in os.getgrouplist(entry.pw_name, entry.pw_gid):
        try:
            names.add(grp.getgrgid(gid).gr_name)
        except KeyError:
            continue
    return Identity(uid=uid, username=entry.pw_name, groups=frozenset(names))


def identify(sock: Any) -> Identity:
    """Identity of the peer on *sock*."""
    return resolve(peer_uid(sock))
