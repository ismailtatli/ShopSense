"""Real R4 navigation/task actions shared by inherited UI regression cases."""

ACADEMIC_ROUTES = {
    "Dataset Explorer": "data",
    "Model Comparison": "modeling",
    "Evaluation Studio": "evaluation",
    "Research & Methodology": "preprocessing",
}


def navigate(at, destination, *, advanced=True):
    target = "Academic Analysis Center" if destination in ACADEMIC_ROUTES else destination
    at.button(key="nav_" + target).click().run()
    if destination in ACADEMIC_ROUTES:
        at.button(key="academic_" + ACADEMIC_ROUTES[destination]).click().run()
    if target == "Prediction Lab" and advanced and any(b.key == "open_advanced" for b in at.button):
        at.button(key="open_advanced").click().run()
    assert not at.exception and not at.error
    return at


def task(at, name):
    at.segmented_control(key="lab_task").set_value(name).run()
    assert not at.exception and not at.error
    return at


def editor(at, which="A"):
    task(at, "Senaryo düzenle")
    at.segmented_control(key="editor_scenario").set_value(which).run()
    return at


def action(at, key):
    if key == "compare_AB":
        task(at, "A/B karşılaştır")
    elif key == "compare_native":
        task(at, "Modelleri karşılaştır")
    elif key in ("explain_tree", "choose_tree"):
        task(at, "Karar yolu")
    elif key.startswith(("submit_", "reset_", "library_")):
        editor(at, key.split("_")[1])
    at.button(key=key).click().run()
    return at
