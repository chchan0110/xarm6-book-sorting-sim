"""Print per-episode quality numbers for a generated book insertion dataset. Reads the file only, no simulator.

Usage: check_quality.py DATASET.hdf5 [--all]
The replay number is the value to pass to mimic_tool.py replay --select_episodes.
Clearance is measured between arm center lines, without link radii, and is not a collision check.
"""

import argparse

import h5py
import numpy as np

LABEL_CHECK = np.array([0.42, -0.0446, 0.30])
HOLDER_CENTER_Y = -0.0446
HOME_TCP = np.array([0.40, -0.0445, 0.4002])
BASE_COLUMN = (np.zeros(3), np.array([0.0, 0.0, 0.267]))
TCP_Z = 0.172
JOINTS = [((0, 0, 0.267), 0.0), ((0, 0, 0), -np.pi / 2), ((0.0535, -0.2845, 0), 0.0),
          ((0.0775, 0.3425, 0), -np.pi / 2), ((0, 0, 0), np.pi / 2), ((0.076, 0.097, 0), -np.pi / 2)]
# Warning limits for the summary. These are review thresholds, not hardware specifications.
LIMITS = {"detour_m": 0.02, "joint_rad_s": 2.5, "accel_m_s2": 5.0, "column_m": 0.15, "home_mm": 5.0, "upright": 0.95,
          "pre_grasp_mm": 2.0}


def joint_origins(q):
    T = np.eye(4)
    out = []
    for (xyz, roll), angle in zip(JOINTS, q):
        c, s = np.cos(roll), np.sin(roll)
        A = np.array([[1, 0, 0, xyz[0]], [0, c, -s, xyz[1]], [0, s, c, xyz[2]], [0, 0, 0, 1]])
        T = T @ A
        out.append(T[:3, 3].copy())
        c, s = np.cos(angle), np.sin(angle)
        T = T @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    return np.array(out), T[:3, 3] + T[:3, 2] * TCP_Z


def segment_distance(a, b, c, d):
    samples = np.linspace(0.0, 1.0, 7)
    p = a + np.outer(samples, b - a)
    r = c + np.outer(samples, d - c)
    return np.linalg.norm(p[:, None] - r[None], axis=-1).min()


def check_episode(name, group, replay_number):
    actions = group["actions"][()]
    obs = group["obs"]
    holder_y = obs["holder_pos"][0, 1]
    target_y = holder_y + HOLDER_CENTER_Y
    joints = obs["joint_pos"][()][:, :6]
    holding = actions[:, 7] > 0.5

    at_label = np.where(holding & (np.linalg.norm(actions[:, :3] - LABEL_CHECK, axis=1) < 0.003))[0]
    lifted = int(np.argmax(holding & (actions[:, 2] > 0.06)))
    leave_label = at_label[-1]
    descent = leave_label + int(np.argmax(actions[leave_label:, 2] < 0.29))
    sideways = actions[leave_label:descent, 1]
    overshoot = max(0.0, target_y - sideways.min())
    past_label = max(0.0, sideways.max() - HOLDER_CENTER_Y)

    released = np.where(actions[:, 7] < 0.65)[0]
    released = released[released > descent][0]
    high = actions[released:][actions[released:, 2] > 0.295]
    back_left = max(0.0, high[: int(np.argmin(high[:, 1])) + 1, 1].max() - target_y)

    column = np.inf
    for q in joints[lifted:descent:10]:
        origins, tcp = joint_origins(q)
        for a, b in ((origins[3], origins[4]), (origins[4], origins[5]), (origins[5], tcp)):
            column = min(column, segment_distance(a, b, *BASE_COLUMN))

    closing = int(np.argmax(actions[:, 7] > 0.02))
    pre_grasp = np.linalg.norm(obs["book_pos"][:closing] - obs["book_pos"][0], axis=1).max()

    w, x, y, z = obs["book_quat"][-1]
    return {
        "name": name,
        "replay": replay_number,
        "success": bool(group.attrs.get("success", False)),
        "holder_center_y": target_y,
        "book_start_y": obs["book_pos"][0, 1],
        "overshoot_m": overshoot,
        "past_label_m": past_label,
        "back_left_m": back_left,
        "joint_rad_s": np.abs(np.diff(joints, axis=0)).max() * 30,
        "accel_m_s2": np.linalg.norm(np.diff(actions[:, :3], n=2, axis=0), axis=1).max() * 900,
        "column_m": column,
        "upright": abs(2 * (y * z + w * x)),
        "book_in_holder_x": obs["book_pos"][-1, 0],
        "book_vs_holder_y": obs["book_pos"][-1, 1] - holder_y,
        "home_mm": np.linalg.norm(obs["eef_pos"][-1] - HOME_TCP) * 1000,
        "pre_grasp_mm": pre_grasp * 1000,
        "seconds": len(actions) / 30,
    }


def warnings_for(r):
    found = []
    if not r["success"]:
        found.append("not marked success")
    if max(r["overshoot_m"], r["past_label_m"], r["back_left_m"]) > LIMITS["detour_m"]:
        found.append("detour")
    if r["joint_rad_s"] > LIMITS["joint_rad_s"]:
        found.append("fast joint")
    if r["accel_m_s2"] > LIMITS["accel_m_s2"]:
        found.append("sharp blend")
    if r["column_m"] < LIMITS["column_m"]:
        found.append("close to base")
    if r["home_mm"] > LIMITS["home_mm"]:
        found.append("not home")
    if r["upright"] < LIMITS["upright"]:
        found.append("book not upright")
    if r["pre_grasp_mm"] > LIMITS["pre_grasp_mm"]:
        found.append("book touched before grasp")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--all", action="store_true", help="Print every episode, not only the ones with warnings")
    args = parser.parse_args()

    with h5py.File(args.dataset, "r") as f:
        names = sorted(f["data"].keys())
        results = [check_episode(name, f["data"][name], i) for i, name in enumerate(names)]

    flagged = [(r, warnings_for(r)) for r in results]
    print(f"{args.dataset}: {len(results)} episodes, {sum(r['success'] for r in results)} marked success")
    print(f"  length                  {min(r['seconds'] for r in results):.1f} to {max(r['seconds'] for r in results):.1f} s")
    print(f"  book moved before grasp max {max(r['pre_grasp_mm'] for r in results):.1f} mm")
    print(f"  holder center y         {min(r['holder_center_y'] for r in results):+.3f} to {max(r['holder_center_y'] for r in results):+.3f} m")
    print(f"  book start y            {min(r['book_start_y'] for r in results):+.3f} to {max(r['book_start_y'] for r in results):+.3f} m")
    print(f"  overshoot past holder   max {max(r['overshoot_m'] for r in results) * 1000:.1f} mm")
    print(f"  back left after insert  max {max(r['back_left_m'] for r in results) * 1000:.1f} mm")
    print(f"  fastest joint           max {max(r['joint_rad_s'] for r in results):.2f} rad/s")
    print(f"  sharpest blend          max {max(r['accel_m_s2'] for r in results):.2f} m/s^2")
    print(f"  wrist to base column    min {min(r['column_m'] for r in results):.3f} m (center lines)")
    print(f"  book upright            min {min(r['upright'] for r in results):.3f} (1 = vertical)")
    print(f"  book off holder center  max {max(abs(r['book_vs_holder_y'] - HOLDER_CENTER_Y) for r in results) * 1000:.1f} mm")
    print(f"  end distance from home  max {max(r['home_mm'] for r in results):.1f} mm")

    shown = flagged if args.all else [item for item in flagged if item[1]]
    print(f"\nEpisodes with warnings: {sum(bool(w) for _, w in flagged)} of {len(flagged)}")
    for r, warnings in shown:
        print(f"  replay {r['replay']:3d} ({r['name']:8s}) holder {r['holder_center_y']:+.3f} | joint {r['joint_rad_s']:.2f} rad/s | "
              f"blend {r['accel_m_s2']:.2f} m/s^2 | base {r['column_m']:.3f} m | {', '.join(warnings) or 'ok'}")

    by_holder = sorted(results, key=lambda r: r["holder_center_y"])
    picks = {"nearest holder": by_holder[-1], "middle holder": by_holder[len(by_holder) // 2], "farthest holder": by_holder[0],
             "sharpest blend": max(results, key=lambda r: r["accel_m_s2"]), "closest to base": min(results, key=lambda r: r["column_m"])}
    print("\nWorth watching:")
    for label, r in picks.items():
        print(f"  {label:16s} --select_episodes {r['replay']}  (holder y {r['holder_center_y']:+.3f})")


if __name__ == "__main__":
    main()
