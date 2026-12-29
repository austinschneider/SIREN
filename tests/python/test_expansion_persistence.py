"""A stopping condition set on the C++ injector, and what the Python injector keeps."""
import pickle
import pytest
import siren
from test_injector_api import _chain_injector, _depth_ge_1

def _rules():
    pt = siren.particles.NuMu
    Rule = siren.injection.SecondaryExpansion.Rule
    return siren.injection.SecondaryExpansion([Rule(pt, child=pt, max_parent_depth=1)])


def test_none_on_the_cpp_injector_leaves_the_primary_only():
    inj = _chain_injector()
    assert all(len(t.tree) == 2 for t in list(inj.generate(on_shortfall="raise")))
    inj.engine.SetStoppingCondition(None)
    assert not inj.engine.HasStoppingCondition()
    inj.reset(events=3)
    assert [len(t.tree) for t in inj.generate(on_shortfall="raise")] == [1, 1, 1]


def test_expansion_rules_on_the_cpp_injector_replace_a_callback():
    inj = _chain_injector()
    engine = inj.engine
    calls = []
    engine.SetStoppingCondition(lambda *args: calls.append(args) or False)
    engine.SetSecondaryExpansion(_rules())
    assert engine.GetSecondaryExpansion() == _rules()
    assert not engine.HasStoppingCondition()
    assert all(len(t.tree) == 2 for t in list(inj.generate(on_shortfall="raise")))
    engine.SetSecondaryExpansion(None)
    assert engine.GetSecondaryExpansion() is None
    inj.reset(events=3)
    assert [len(t.tree) for t in inj.generate(on_shortfall="raise")] == [1, 1, 1]
    assert not calls


@pytest.mark.parametrize("archived_rules", [False, True])
def test_raw_v2_load_replaces_control_policy(tmp_path, archived_rules):
    saved = _chain_injector()
    saved.engine.SetSecondaryExpansion(_rules() if archived_rules else None)
    path = str(tmp_path / "policy")
    saved.engine.SaveInjector(path)
    inj = _chain_injector()
    calls = []
    inj.engine.SetStoppingCondition(lambda *args: calls.append(args) or False)
    inj.engine.LoadInjector(path)
    assert inj.engine.GetSecondaryExpansion() == (_rules() if archived_rules else None)
    assert not inj.engine.HasStoppingCondition()
    assert all(len(t.tree) == (2 if archived_rules else 1)
               for t in list(inj.generate(on_shortfall="raise")))
    assert not calls


def test_the_stopping_condition_of_an_injector_is_the_one_of_its_constructor():
    inj = _chain_injector(events=3)
    assert inj.stopping_condition is _depth_ge_1
    # The C++ injector follows a change made to it directly. This object does
    # not, and its pickle holds the condition that the constructor received.
    inj.engine.SetStoppingCondition(None)
    assert inj.stopping_condition is _depth_ge_1
    restored = pickle.loads(pickle.dumps(inj))
    assert restored.stopping_condition is _depth_ge_1
    assert [len(t.tree) for t in restored.generate(on_shortfall="raise")] == [2, 2, 2]
