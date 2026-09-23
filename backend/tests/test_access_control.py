import json

from app.access_control import AccessControl


def test_users_roles_course_permissions_and_audit_are_persisted(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_ADMIN_USERNAME", "owner")
    monkeypatch.setenv("RAG_ADMIN_PASSWORD", "admin-secret")
    monkeypatch.setenv(
        "RAG_USERS_JSON",
        json.dumps([
            {"username": "student", "password": "student-secret", "role": "student"},
            {"username": "reviewer", "password": "reviewer-secret", "role": "reviewer"},
        ]),
    )
    access = AccessControl(tmp_path / "activity.sqlite3")

    student = access.require(f"Bearer {access.login('student', 'student-secret')}")
    assert student.role == "student"
    assert access.can(student, "signals", "read") is False
    access.grant_permission("signals", "student", "student", "owner")
    assert access.can(student, "signals", "read") is True
    assert access.can(student, "signals", "write") is False

    access.audit(student, "course.read", course_id="signals", resource="lesson.pdf")
    rows = access.list_audit_logs(course_id="signals")
    assert rows[0]["actor"] == "student"
    assert rows[0]["action"] == "course.read"


def test_disabled_auth_keeps_local_development_compatibility(tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("RAG_USERS_JSON", raising=False)
    access = AccessControl(tmp_path / "activity.sqlite3")

    principal = access.require(None)

    assert principal.username == "admin"
    assert principal.role == "admin"
