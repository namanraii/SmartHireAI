"""Tests for the education component of the weighted candidate score."""
import pytest

from utils.experience_scorer import _education_score


@pytest.mark.parametrize(
    "text, expected",
    [
        ("PhD in Machine Learning, IIT Delhi", 1.0),
        ("Ph.D. candidate in NLP", 1.0),
        ("M.Tech in Computer Science", 0.85),
        ("Master's degree in Data Science", 0.85),
        ("MBA, Finance", 0.85),
        ("M.E. in Electronics", 0.85),
        ("B.Tech in CSE (AI & ML), 2028", 0.70),
        ("Bachelor of Science in Physics", 0.70),
        ("B.E. Mechanical Engineering", 0.70),
        ("BCA graduate", 0.70),
        ("Diploma in Electronics", 0.50),
        ("Self-taught developer", 0.30),
    ],
)
def test_degree_levels(text, expected):
    assert _education_score(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Words ending in "me"/"be" used to be read as M.E./B.E. degrees.
        ("B.Tech in Computer Science. Built tools in my free time to automate work.", 0.70),
        ("Diploma in Electronics. I like to code at home sometimes.", 0.50),
        ("Self-taught developer; I describe APIs well", 0.30),
        # "mastered" and "scrum master" are not Master's degrees.
        ("B.Sc Physics. Mastered Python and pandas.", 0.70),
        ("B.Tech. Worked as Scrum Master for a 6-person team.", 0.70),
    ],
)
def test_ordinary_words_are_not_degrees(text, expected):
    assert _education_score(text) == expected
