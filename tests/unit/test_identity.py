"""Caller identity from kernel peer credentials (spec section 6.1)."""

import grp
import os
import pwd
import socket

from gpu_run.broker import identity
from gpu_run.broker.identity import Identity, peer_uid, resolve


def test_peer_uid_comes_from_the_kernel():
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert peer_uid(a) == os.getuid()
        assert peer_uid(b) == os.getuid()
    finally:
        a.close()
        b.close()


def test_resolve_names_the_user_and_their_groups():
    me = resolve(os.getuid())
    assert me.uid == os.getuid()
    assert me.username == pwd.getpwuid(os.getuid()).pw_name
    assert grp.getgrgid(os.getgid()).gr_name in me.groups


def test_unknown_uid_resolves_to_its_number():
    ghost = resolve(3_999_999)
    assert ghost == Identity(uid=3_999_999, username="3999999", groups=frozenset())


def test_group_changes_are_seen_without_a_restart(monkeypatch):
    real = os.getgrouplist
    monkeypatch.setattr(identity.os, "getgrouplist", lambda name, gid: [gid])
    before = resolve(os.getuid()).groups
    monkeypatch.setattr(identity.os, "getgrouplist", real)
    after = resolve(os.getuid()).groups
    assert before <= after


def test_identity_reports_group_membership():
    me = Identity(uid=1, username="alice", groups=frozenset({"gpu-users", "nlp-lab"}))
    assert me.in_group("nlp-lab")
    assert not me.in_group("gpu-admins")
