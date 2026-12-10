"""Capped review launcher entry point, invoked as a standalone script in the launch process."""
import os
import sqlite3
import sys


def main(database, call, allowance, launcher, *args):
    with sqlite3.connect(database, timeout=60) as db:
        updated = db.execute("UPDATE calls SET preflight_usd=? WHERE id=? AND stage='S9R' "
                             "AND status='sent' AND preflight_usd IS NULL", (float(allowance), int(call)))
        if updated.rowcount != 1:
            raise RuntimeError("review launch requires an unused sent reservation")
    db.close()
    try:
        os.execvp(launcher, [launcher, *args])
    except OSError:
        # exec returned to this process, so the launcher could not have pinged.
        with sqlite3.connect(database, timeout=60) as db:
            db.execute("UPDATE calls SET preflight_usd=NULL, "
                       "usd=CASE WHEN cost_kind='reservation' THEN usd ELSE usd-preflight_usd END "
                       "WHERE id=? AND stage='S9R' AND preflight_usd=?", (int(call), float(allowance)))
        raise


if __name__ == "__main__":
    main(*sys.argv[1:])
