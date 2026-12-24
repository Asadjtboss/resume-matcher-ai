import pytest
from matcher.taxonomy.normalizer import extract_skills, load_taxonomy


def test_taxonomy_meets_minimum_size():
    taxonomy = load_taxonomy()
    total_aliases = sum(len(v) for v in taxonomy.values())
    assert len(taxonomy) >= 60
    assert total_aliases >= 80


def test_empty_and_whitespace_text():
    assert extract_skills("") == {"canonical_skills": [], "matched_aliases": []}
    assert extract_skills("   \n\t  ") == {"canonical_skills": [], "matched_aliases": []}


def test_basic_python_and_ml_aliases():
    res = extract_skills("Experienced with Python3, sklearn, and PyTorch.")
    assert res["canonical_skills"] == ["python", "pytorch", "scikit-learn"]
    assert "python3" in res["matched_aliases"]
    assert "sklearn" in res["matched_aliases"]


def test_punctuation_skill_cpp_and_c_distinction():
    res = extract_skills("Systems programming in C++ and modern Cpp.")
    assert res["canonical_skills"] == ["cpp"]
    assert "c" not in res["canonical_skills"]


def test_punctuation_skill_csharp_and_dotnet():
    res = extract_skills("Built enterprise APIs using C# and .NET Core.")
    assert res["canonical_skills"] == ["csharp", "dotnet"]
    assert "c" not in res["canonical_skills"]


def test_nodejs_and_vuejs_variants():
    res = extract_skills("Fullstack stack: NodeJS, Node.js, Vue 3, and Vue.js")
    assert res["canonical_skills"] == ["nodejs", "vue"]


def test_false_positive_go_inside_google_and_good():
    res = extract_skills("Used Google Sheets, Google Docs, and demonstrated good leadership.")
    assert "go" not in res["canonical_skills"]
    assert res == {"canonical_skills": [], "matched_aliases": []}


def test_true_positive_go_and_golang():
    res = extract_skills("Microservices written in Go and Golang.")
    assert res["canonical_skills"] == ["go"]


def test_false_positive_r_inside_react_and_words():
    res = extract_skills("Frontend engineer skilled in React, Redux, and REST APIs.")
    assert "r" not in res["canonical_skills"]
    assert "react" in res["canonical_skills"]
    assert "redux" in res["canonical_skills"]


def test_true_positive_r_language():
    res = extract_skills("Statistical modeling using R and Pandas.")
    assert res["canonical_skills"] == ["pandas", "r"]


def test_duplicate_aliases_return_unique_sorted():
    res = extract_skills("Python, python, PYTHON3, py, PostgreSQL, Postgres, psql")
    assert res["canonical_skills"] == ["postgresql", "python"]


def test_skills_wrapped_in_parentheses_or_slashes():
    res = extract_skills("Cloud/DevOps (Docker/Kubernetes/AWS) with CI/CD.")
    assert res["canonical_skills"] == ["aws", "ci-cd", "docker", "kubernetes"]


def test_case_insensitivity():
    res = extract_skills("FASTAPI, MONGODB, REDIS, AND GRAPHQL")
    assert res["canonical_skills"] == ["fastapi", "graphql", "mongodb", "redis"]


def test_multi_word_skills():
    res = extract_skills("Data pipelines with Apache Spark, Apache Airflow, and Hugging Face.")
    assert res["canonical_skills"] == ["airflow", "apache-spark", "huggingface"]


def test_no_partial_word_matches_for_js_or_ts():
    res = extract_skills("Adjusting objects and assets in production.")
    assert "javascript" not in res["canonical_skills"]
    assert "typescript" not in res["canonical_skills"]


def test_no_partial_match_for_sql_in_nosql():
    res = extract_skills("Worked exclusively with NoSQL databases.")
    assert "sql" not in res["canonical_skills"]


def test_return_structure_keys_and_sorting():
    res = extract_skills("Docker, AWS, Python")
    assert set(res.keys()) == {"canonical_skills", "matched_aliases"}
    assert res["canonical_skills"] == sorted(res["canonical_skills"])
    assert res["matched_aliases"] == sorted(res["matched_aliases"])
