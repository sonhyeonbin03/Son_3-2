"""Reproduce delayed callbacks instead of relying only on grid default prototypes."""
from app import condition_selection as selection

KEYS=["111","110","101","011","100","010","001","000"]


def test_late_grid_and_dropdown_defaults_cannot_undo_newer_dropdown_choice():
    state={}
    initial=selection.ensure(state,"event",KEYS,"111")
    state["grid0"]={"selection":{"rows":[3]}}
    assert selection.grid_changed(state,"grid0","event",KEYS,initial["revision"],"111")
    assert state[selection.slot("event")]["value"]=="011"
    state["dropdown1"]="110"
    assert selection.dropdown_changed(state,"dropdown1","event",KEYS,1,"011")
    assert state[selection.slot("event")]["value"]=="110"
    # The browser delivers old grid events/defaults after the newer dropdown event.
    assert not selection.grid_changed(state,"grid0","event",KEYS,0,"111")
    state["grid1"]={"selection":{"rows":[3]}}
    assert not selection.grid_changed(state,"grid1","event",KEYS,1,"011")
    state["old_dropdown"]="111"
    assert not selection.dropdown_changed(state,"old_dropdown","event",KEYS,0,"111")
    current=selection.ensure(state,"event",KEYS,"111")
    assert current["value"]=="110" and current["revision"]==2


def test_new_grid_default_is_noop_but_current_user_row_is_accepted():
    state={}
    selection.ensure(state,"event",KEYS,"111")
    state["grid"]={"selection":{"rows":[0]}}
    assert not selection.grid_changed(state,"grid","event",KEYS,0,"111")
    assert state[selection.slot("event")]["revision"]==0
    state["grid"]={"selection":{"rows":[2]}}
    assert selection.grid_changed(state,"grid","event",KEYS,0,"111")
    assert state[selection.slot("event")]["value"]=="101"


def test_history_restore_invalidates_old_callbacks_even_if_mask_is_unchanged():
    state={}
    selection.ensure(state,"event",KEYS,"111")
    assert selection.choose(state,"event",KEYS,"110")
    assert selection.choose(state,"event",KEYS,"110",force_revision=True)
    state["before_restore"]={"selection":{"rows":[3]}}
    assert not selection.grid_changed(state,"before_restore","event",KEYS,1,"110")
    assert state[selection.slot("event")]["value"]=="110"


def test_widget_cleanup_does_not_reset_authoritative_mask_to_base():
    state={}
    selection.ensure(state,"event",KEYS,"111")
    selection.choose(state,"event",KEYS,"110")
    state["widget"]="110"
    del state["widget"]
    assert not selection.dropdown_changed(state,"widget","event",KEYS,1,"110")
    assert selection.ensure(state,"event",KEYS,"111")["value"]=="110"


def test_layout_and_event_changes_reject_callbacks_from_previous_render():
    state={}
    selection.ensure(state,"eventA",KEYS,"111")
    state["gridA"]={"selection":{"rows":[3]}}
    selection.ensure(state,"eventA",["101","100","001","000"],"101")
    assert not selection.grid_changed(state,"gridA","eventA",KEYS,0,"111")
    selection.ensure(state,"eventB",KEYS,"111")
    assert not selection.choose(state,"eventA",["101","100","001","000"],"100")
    assert state[selection.slot("eventB")]["value"]=="111"
