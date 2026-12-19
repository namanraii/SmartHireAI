"""Tests for the skill recommendation engine."""
from features.recommender import (
    SKILL_RESOURCES,
    generate_learning_path,
    get_recommendations,
)


def test_high_priority_skills_beyond_max_recs_are_not_dropped():
    # compute_skill_gap returns missing skills sorted alphabetically, so
    # HIGH-priority skills near the end of the alphabet used to be truncated
    # before priority sorting ran.
    missing = [
        "agile", "angular", "bash", "bootstrap", "css",
        "django", "express", "flask", "git", "go",
        "machine learning", "python", "sql",
    ]
    recs = get_recommendations(missing, max_recs=5)
    skills = [r["skill"] for r in recs]
    assert len(recs) == 5
    assert skills[:3] == ["machine learning", "python", "sql"]
    assert all(r["priority"] == "HIGH" for r in recs[:3])


def test_generate_learning_path_surfaces_high_priority_with_many_missing_skills():
    missing = [
        "agile", "angular", "ansible", "apache", "arduino",
        "bash", "bitbucket", "blockchain", "bootstrap", "cassandra",
        "css", "dart", "django", "express", "flask",
        "git", "python", "sql", "docker",
    ]
    path = generate_learning_path(missing)
    phase1_skills = [r["skill"] for r in path["phase_1_immediate"]]
    phase2_skills = [r["skill"] for r in path["phase_2_short_term"]]
    assert phase1_skills == ["python", "sql"]
    assert phase2_skills == ["docker"]
    assert path["total_skills_recommended"] == 15


def test_deduplicates_case_insensitively_and_skips_blanks():
    recs = get_recommendations(["  ", "Python", "python", "  SQL  ", "sql", ""])
    assert [r["skill"] for r in recs] == ["Python", "SQL"]


def test_empty_or_non_positive_max_recs_returns_empty():
    assert get_recommendations([]) == []
    assert get_recommendations(["python", "sql"], max_recs=0) == []
    assert get_recommendations(["python", "sql"], max_recs=-3) == []


def test_resource_urls_known_and_fallback():
    recs = get_recommendations(["Python", "Vector Databases"])
    by_skill = {r["skill"]: r for r in recs}
    assert by_skill["Python"]["resource_url"] == SKILL_RESOURCES["python"]
    assert (
        by_skill["Vector Databases"]["resource_url"]
        == "https://www.google.com/search?q=learn+vector+databases"
    )
