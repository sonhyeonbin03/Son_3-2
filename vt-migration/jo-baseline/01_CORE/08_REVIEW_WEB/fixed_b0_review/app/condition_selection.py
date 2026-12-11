"""One durable selection; widget callbacks are accepted only for their render epoch."""
ACTIVE_CONTEXT = "desk_active_condition_context"


def slot(context):
    return "desk_authoritative_condition_" + context


def ensure(state, context, keys, base_key):
    layout = list(keys)
    name = slot(context)
    previous = state.get(name)
    if not isinstance(previous, dict):
        current = {"value": base_key, "revision": 0, "layout": layout}
    elif previous.get("layout") != layout or previous.get("value") not in layout:
        value = previous.get("value") if previous.get("value") in layout else base_key
        current = {"value": value, "revision": int(previous.get("revision", 0))+1, "layout": layout}
    else:
        current = dict(previous)
    state[name] = current
    state[ACTIVE_CONTEXT] = context
    return dict(current)


def choose(state, context, keys, value, expected_revision=None, rendered_value=None, force_revision=False):
    current = state.get(slot(context))
    if state.get(ACTIVE_CONTEXT) != context or not isinstance(current, dict):
        return False
    if list(keys) != current.get("layout") or value not in keys:
        return False
    if expected_revision is not None:
        if current.get("revision") != expected_revision or current.get("value") != rendered_value:
            return False
        # A newly mounted grid/dropdown may emit its default selection; it is not a user change.
        if value == rendered_value:
            return False
    if value == current["value"] and not force_revision:
        return False
    state[slot(context)] = {"value": value, "revision": current["revision"]+1, "layout": list(keys)}
    return True


def dropdown_changed(state, widget_key, context, keys, revision, rendered_value):
    return choose(state,context,keys,state.get(widget_key),revision,rendered_value)


def grid_changed(state, widget_key, context, keys, revision, rendered_value):
    indices = state.get(widget_key,{}).get("selection",{}).get("rows",[])
    if not indices or not isinstance(indices[0], int) or not 0 <= indices[0] < len(keys):
        return False
    return choose(state,context,keys,keys[indices[0]],revision,rendered_value)
