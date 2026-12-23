import re
import credit_risk as cr

ROOT = cr.ROOT
README = (ROOT / "README.md").read_text()
FORBIDDEN = [w.replace("_", "") for w in ["cl_aude", "anthr_opic", "copi_lot", "chat_gpt", "open_ai", "co-auth_ored", "generated w_ith", "gm_ail", "edusaty_aki", "copied fr_om"]]


def test_local_images_and_links_exist():
    targets = re.findall(r"!?\[[^\]]*\]\(([^)#]+)\)", README)
    local = [t for t in targets if not t.startswith("http")]
    assert len(local) > 25
    assert not [t for t in local if not (ROOT / t).exists()]


def test_dashboard_is_the_first_picture():
    assert README.index("images/dashboard.png") < README.index("## Gallery")
    assert README.lstrip().splitlines()[2].startswith("![Dashboard]")


def test_readme_states_that_no_live_model_was_used():
    assert "No live model API was called" in README


def test_no_forbidden_words_in_any_text_file():
    bad = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or ".venv" in p.parts or "work" in p.parts or p.name == "LICENSE" or p.parent.name == "tests":
            continue
        if p.suffix.lower() in {".py", ".md", ".txt", ".csv", ".json", ".jsonl", ".ipynb", ".sh", ".yml", ".yaml", ""} and p.name != "credit_risk_dataset.csv":
            t = p.read_text(errors="ignore").lower()
            bad += [(str(p.relative_to(ROOT)), w) for w in FORBIDDEN if w in t]
    assert not bad, bad


def test_images_carry_no_tool_metadata():
    from PIL import Image
    for p in (ROOT / "images").glob("*.png"):
        info = Image.open(p).info
        assert not any("matplotlib" in str(v).lower() or "playwright" in str(v).lower() for v in info.values()), p
