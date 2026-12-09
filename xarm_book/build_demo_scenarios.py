"""Turn the Mimic episodes of the demo layout into the 54 test scenarios, and check their quality. Reads files only.

Each (name tag layout, book) pair decides one target holder. The 18 pairs come from 6 layouts x 3 books, and each
holder is the target of 6 of them. The episodes generated for a holder are dealt out to its 6 pairs in turn, 3 each.
The robot's motion depends only on the target holder and the book's placement; the layout and the book only change
what the cameras would see, so they are stored as labels on each episode.

Usage: build_demo_scenarios.py [--dir datasets/demo] [--per-pair 3]
Writes demo_54.hdf5 (all scenarios, with layout, book, slot and prompt attributes) and scenarios.csv.
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from demo_content import BOOKS, LAYOUTS

SLOTS = ("left", "center", "right")
SLOT_CENTER_Y = {"left": 0.0, "center": -0.2031, "right": -0.4014}
BOOK_NOMINAL = np.array([0.3624, -0.5479])
HOME_TCP = np.array([0.40, -0.0445, 0.4002])
# Warning limits for the summary. These are review thresholds, not hardware specifications.
LIMITS = {"pre_grasp_mm": 2.0, "joint_rad_s": 2.5, "accel_m_s2": 5.0, "home_mm": 5.0, "upright": 0.95, "still_s": 3.0}


def pairs_for(slot):
    """The (layout, category) pairs whose target is this holder, in a fixed order."""
    return [(layout, category) for layout, order in LAYOUTS.items() for category in order if SLOTS[order.index(category)] == slot]


def longest_still(actions, dt=1 / 30):
    """Longest stretch, in seconds, where the commanded TCP and gripper both stay still."""
    speed = np.linalg.norm(np.diff(actions[:, :3], axis=0), axis=1) / dt
    grip = np.abs(np.diff(actions[:, 7])) / dt
    still = (speed < 0.001) & (grip < 0.01)
    best = run = 0
    for s in still:
        run = run + 1 if s else 0
        best = max(best, run)
    return best * dt


def check(group):
    actions = group["actions"][()]
    obs = group["obs"]
    book = obs["book_pos"][()]
    w, x, y, z = obs["book_quat"][-1]
    closing = int(np.argmax(actions[:, 7] > 0.02))
    final_slot = min(SLOTS, key=lambda s: abs(book[-1, 1] - SLOT_CENTER_Y[s]))
    joints = obs["joint_pos"][()][:, :6]
    return {
        "success": bool(group.attrs.get("success", False)),
        "final_slot": final_slot,
        "book_dx_mm": (book[0, 0] - BOOK_NOMINAL[0]) * 1000,
        "book_dy_mm": (book[0, 1] - BOOK_NOMINAL[1]) * 1000,
        "pre_grasp_mm": np.linalg.norm(book[:closing] - book[0], axis=1).max() * 1000,
        "joint_rad_s": np.abs(np.diff(joints, axis=0)).max() * 30,
        "accel_m_s2": np.linalg.norm(np.diff(actions[:, :3], n=2, axis=0), axis=1).max() * 900,
        "still_s": longest_still(actions),
        "upright": abs(2 * (y * z - w * x)),
        "home_mm": np.linalg.norm(obs["eef_pos"][-1] - HOME_TCP) * 1000,
        "seconds": len(actions) / 30,
    }


def warnings_for(r, slot):
    found = []
    if not r["success"]:
        found.append("not marked success")
    if r["final_slot"] != slot:
        found.append(f"ended in {r['final_slot']} holder")
    for key, label in (("pre_grasp_mm", "book touched before grasp"), ("joint_rad_s", "fast joint"),
                       ("accel_m_s2", "sharp blend"), ("home_mm", "not home"), ("still_s", "long pause")):
        if r[key] > LIMITS[key]:
            found.append(label)
    if r["upright"] < LIMITS["upright"]:
        found.append("book not upright")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=str(Path(__file__).parent / "datasets" / "demo"))
    parser.add_argument("--per-pair", type=int, default=3)
    args = parser.parse_args()
    folder = Path(args.dir)
    rows = []
    with h5py.File(folder / "demo_54.hdf5", "w") as out:
        data_out = out.create_group("data")
        for slot in SLOTS:
            with h5py.File(folder / f"generated_{slot}.hdf5", "r") as f:
                for key, value in f["data"].attrs.items():
                    data_out.attrs[key] = value
                names = sorted(f["data"].keys(), key=lambda n: int(n.split("_")[-1]))
                pairs = pairs_for(slot)
                needed = len(pairs) * args.per_pair
                if len(names) < needed:
                    raise SystemExit(f"{slot}: {len(names)} generated episodes, {needed} needed")
                for i, name in enumerate(names[:needed]):
                    layout, category = pairs[i % len(pairs)]
                    index = len(rows)
                    new = f"demo_{index}"
                    f.copy(f["data"][name], data_out, name=new)
                    group = data_out[new]
                    prompt = f"carry the book to the {slot} shelf"
                    group.attrs.update({"layout": layout, "category": category, "book": BOOKS[category]["title"],
                                        "slot": slot, "prompt": prompt, "source": f"generated_{slot}.hdf5/{name}"})
                    result = check(group)
                    rows.append({"episode": new, "layout": layout, "category": category, "book": BOOKS[category]["title"],
                                 "slot": slot, "prompt": prompt, **result, "warnings": "; ".join(warnings_for(result, slot))})
        data_out.attrs["total"] = sum(len(out["data"][n]["actions"]) for n in out["data"])
    with open(folder / "scenarios.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    def span(key, scale=1.0, fmt="{:.1f}"):
        values = [r[key] * scale for r in rows]
        return f"{fmt.format(min(values))} to {fmt.format(max(values))}"

    print(f"{folder / 'demo_54.hdf5'}: {len(rows)} scenarios, {sum(r['success'] for r in rows)} marked success")
    for label, key, values in (("per layout", "layout", LAYOUTS), ("per book", "category", BOOKS), ("per holder", "slot", SLOTS)):
        counts = ", ".join(f"{v} {sum(r[key] == v for r in rows)}" for v in values)
        print(f"  {label:<22} {counts}")
    print(f"  ended in target holder {sum(r['final_slot'] == r['slot'] for r in rows)} of {len(rows)}")
    print(f"  book placement x       {span('book_dx_mm')} mm, y {span('book_dy_mm')} mm from nominal")
    print(f"  book moved before grasp max {max(r['pre_grasp_mm'] for r in rows):.1f} mm")
    print(f"  fastest joint          max {max(r['joint_rad_s'] for r in rows):.2f} rad/s")
    print(f"  sharpest blend         max {max(r['accel_m_s2'] for r in rows):.2f} m/s^2")
    print(f"  longest pause          max {max(r['still_s'] for r in rows):.1f} s")
    print(f"  book upright           min {min(r['upright'] for r in rows):.3f} (1 = vertical)")
    print(f"  end distance from home max {max(r['home_mm'] for r in rows):.1f} mm")
    print(f"  length                 {span('seconds')} s")
    flagged = [r for r in rows if r["warnings"]]
    print(f"Scenarios with warnings: {len(flagged)} of {len(rows)}")
    for r in flagged:
        print(f"  {r['episode']} {r['layout']} {r['category']} -> {r['slot']}: {r['warnings']}")


if __name__ == "__main__":
    main()
