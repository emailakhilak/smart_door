from datetime import datetime

from database.db_manager import record_visit


def describe_time(then, now):
    clock = then.strftime("%I:%M %p").lstrip("0")
    days = (now.date() - then.date()).days
    if days == 0:
        return f"today at {clock}"
    if days == 1:
        return f"yesterday at {clock}"
    return f"on {then.strftime('%B')} {then.day}, {then.year}"


def record_and_describe_visit(name, now=None):
    now = now or datetime.now()
    count, previous = record_visit(name, now)
    if previous is None:
        return ""
    return f"{name} has visited {count} times. The last visit was {describe_time(previous, now)}."
