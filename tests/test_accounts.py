import sqlite3

import pytest

from retiresim.accounts import MAX_FAILED, MAX_PLANS, AccountError, AccountStore


@pytest.fixture()
def store(tmp_path):
    return AccountStore(tmp_path / "t.db")


def test_sign_up_and_sign_in(store):
    store.create_account("Maya.R", "correct horse", "Maya")
    who = store.sign_in("maya.r", "correct horse")
    assert who == {"username": "maya.r", "name": "Maya"}


def test_password_is_not_stored(store, tmp_path):
    store.create_account("maya", "correct horse")
    raw = sqlite3.connect(tmp_path / "t.db").execute("SELECT * FROM users").fetchall()
    assert "correct horse" not in repr(raw)
    salt, digest = raw[0][2], raw[0][3]
    assert len(salt) == 16 and len(digest) == 32


def test_same_password_gets_different_hashes(store, tmp_path):
    store.create_account("one", "same password")
    store.create_account("two", "same password")
    hashes = [r[0] for r in sqlite3.connect(tmp_path / "t.db").execute("SELECT hash FROM users")]
    assert hashes[0] != hashes[1]


def test_bad_logins_give_one_message(store):
    store.create_account("maya", "correct horse")
    for user, pw in (("maya", "wrong password"), ("nobody", "correct horse"), ("!!", "x")):
        with pytest.raises(AccountError, match="do not match"):
            store.sign_in(user, pw)


def test_validation(store):
    with pytest.raises(AccountError):
        store.create_account("ab", "correct horse")
    with pytest.raises(AccountError):
        store.create_account("maya", "short")
    store.create_account("maya", "correct horse")
    with pytest.raises(AccountError, match="taken"):
        store.create_account("MAYA", "another password")


def test_lock_after_repeated_failures(store):
    store.create_account("maya", "correct horse")
    for _ in range(MAX_FAILED):
        with pytest.raises(AccountError):
            store.sign_in("maya", "nope nope nope")
    with pytest.raises(AccountError, match="Too many"):
        store.sign_in("maya", "correct horse")


def test_success_resets_failure_count(store):
    store.create_account("maya", "correct horse")
    for _ in range(MAX_FAILED - 1):
        with pytest.raises(AccountError):
            store.sign_in("maya", "nope nope nope")
    store.sign_in("maya", "correct horse")
    with pytest.raises(AccountError, match="do not match"):
        store.sign_in("maya", "nope nope nope")


def test_saved_plans_are_private_and_updatable(store):
    store.create_account("maya", "correct horse")
    store.create_account("sam", "another password")
    store.save_plan("maya", "Base case", "{\"a\": 1}")
    store.save_plan("maya", "Base case", "{\"a\": 2}")          # same name overwrites
    store.save_plan("maya", "Early", "{}")
    assert store.load_plan("maya", "Base case") == "{\"a\": 2}"
    assert sorted(store.list_plans("maya")) == ["Base case", "Early"]
    assert store.list_plans("sam") == []
    with pytest.raises(AccountError):
        store.load_plan("sam", "Base case")
    store.delete_plan("maya", "Early")
    assert store.list_plans("maya") == ["Base case"]


def test_plan_limits(store):
    store.create_account("maya", "correct horse")
    with pytest.raises(AccountError):
        store.save_plan("maya", "  ", "{}")
    for i in range(MAX_PLANS):
        store.save_plan("maya", f"p{i}", "{}")
    with pytest.raises(AccountError, match="Delete one"):
        store.save_plan("maya", "one too many", "{}")
    store.save_plan("maya", "p0", "{\"x\": 1}")                  # overwriting is still allowed


def test_delete_account_needs_password(store):
    store.create_account("maya", "correct horse")
    store.save_plan("maya", "A", "{}")
    with pytest.raises(AccountError):
        store.delete_account("maya", "wrong password")
    store.delete_account("maya", "correct horse")
    with pytest.raises(AccountError):
        store.sign_in("maya", "correct horse")
    assert store.list_plans("maya") == []


def test_data_survives_a_new_store_object(tmp_path):
    AccountStore(tmp_path / "t.db").create_account("maya", "correct horse")
    assert AccountStore(tmp_path / "t.db").sign_in("maya", "correct horse")["name"] == "maya"
