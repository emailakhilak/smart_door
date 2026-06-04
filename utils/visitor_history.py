from database.db_manager import update_visit_history, get_visit_history

def record_and_describe_visit(label):
    """
    Records the visit and returns a description string.
    Example: "This visitor has been seen 3 times. Last seen on May 28, 2025."
    """
    update_visit_history(label)
    history = get_visit_history(label)
    if history:
        count, last_seen = history
        if count > 1:
            return f"This visitor has been seen {count} times. Last seen on {last_seen}."
    return ""