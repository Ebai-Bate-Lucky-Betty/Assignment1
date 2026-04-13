"""
University of Yaounde I — Department of Computer Science
Automatic Timetable Generator
==============================
Solver  : Google OR-Tools CP-SAT
Data    : subjects.json  +  rooms.json

USAGE
-----
    pip install ortools
    python timetable_uyi.py                         # uses subjects.json + rooms.json in same folder
    python timetable_uyi.py subjects.json rooms.json  # explicit paths

MATHEMATICAL MODEL
------------------
Sets
  C  = classes (one per niveau × semester: L1-S1, L1-S2, …, L4-S2)
  S  = subjects (by code, e.g. INF111)
  T  = teachers (last-name key from JSON)
  R  = rooms (by "num" field from JSON, all INFO rooms)
  D  = {0,…,5}   Monday … Saturday
  P  = {0,…,4}   Period 1 … Period 5

Decision variable
  x[c, s, t, r, d, p] ∈ {0, 1}
  = 1  iff  class c takes subject s, taught by teacher t,
            in room r, on day d at period p

Objective — maximise before-noon sessions  (Specification 4)
  Maximise  ∑  (W_MAX − w_p) · x[c,s,t,r,d,p]
  Period weights:  w = [1, 2, 5, 8, 13]    (w1 < w2 < w3 < w4 < w5 > 0)
  → Period 1 (07:00-09:55) scores 12, Period 2 (10:05-12:55) scores 11,
    later periods score 8 / 5 / 0  →  solver prefers morning slots.

Constraints
  C1  No class double-booked at (d,p)
        ∑_{s,t,r}  x[c,s,t,r,d,p] ≤ 1      ∀ c, d, p

  C2  No room double-booked at (d,p)
        ∑_{c,s,t}  x[c,s,t,r,d,p] ≤ 1      ∀ r, d, p

  C3  No teacher double-booked at (d,p)
        ∑_{c,s,r}  x[c,s,t,r,d,p] ≤ 1      ∀ t, d, p

  C4  Each curriculum subject scheduled exactly once per week
        ∑_{t,r,d,p}  x[c,s,t,r,d,p] = 1    ∀ (c,s) with curriculum[c][s] = 1

  C5  Only curriculum subjects may be assigned
        x[c,s,t,r,d,p] = 0  if curriculum[c][s] = 0
        (enforced by variable pruning — variables simply not created)
"""

import json
import sys
import textwrap
from itertools import product as iprod
from ortools.sat.python import cp_model

# ─────────────────────────────────────────────────────────────────────────────
# SCHEDULE CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
PERIODS = [
    "P1  07:00-09:55",
    "P2  10:05-12:55",
    "P3  13:05-15:55",
    "P4  16:05-18:55",
    "P5  19:05-21:55",
]
# w1 < w2 < w3 < w4 < w5  (all > 0, as per specification)
PERIOD_WEIGHTS = [1, 2, 5, 8, 13]
W_MAX = max(PERIOD_WEIGHTS)
NUM_DAYS = 6
NUM_PERIODS = 5


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def teacher_key(lecturer_list: list) -> str:
    """Canonical teacher identifier = uppercase last name from ['LAST','first']."""
    last = lecturer_list[0].strip().upper() if lecturer_list else ""
    return last if last else ""


def load_data(subjects_path: str, rooms_path: str) -> dict:
    """
    Parse the two JSON files and return a unified data dictionary:
      - classes           : list of class labels  e.g. ["L1-S1", "L1-S2", …]
      - classes_subjects  : {class_label: [subject_code, …]}
      - all_subjects      : {code: {name, code}}
      - teacher_courses   : {teacher_key: {code, …}}
      - rooms             : [room_num, …]
    """
    with open(subjects_path, encoding="utf-8") as f:
        subj_raw = json.load(f)
    with open(rooms_path, encoding="utf-8") as f:
        rooms_raw = json.load(f)

    # ── rooms ─────────────────────────────────────────────────────────────────
    rooms = [r["num"] for r in rooms_raw["Informatique"]]

    # ── parse subjects ────────────────────────────────────────────────────────
    classes_subjects: dict[str, list] = {}   # class → [code, …]
    all_subjects: dict[str, dict] = {}       # code  → {name, code}
    teacher_courses: dict[str, set] = {}     # teacher → {code, …}

    for niveau, semesters in subj_raw["niveau"].items():
        for sem, sem_data in semesters.items():
            subjects_list = sem_data.get("subjects", [])
            if not subjects_list:
                continue

            class_label = f"L{niveau}-{sem.upper()}"
            classes_subjects[class_label] = []

            for subj in subjects_list:
                code = subj.get("code", "").strip()
                name = subj.get("name", code)
                if isinstance(name, list):                   # data quirk in JSON
                    name = " ".join(n for n in name if n).strip() or code
                if not code:
                    continue

                all_subjects[code] = {"name": name or code, "code": code}
                classes_subjects[class_label].append(code)

                # Course lecturer
                cl = subj.get("Course Lecturer", ["", ""])
                tk = teacher_key(cl)
                if tk:
                    teacher_courses.setdefault(tk, set()).add(code)

                # All assistant-lecturer fields
                for key, val in subj.items():
                    if key.lower().startswith("assitant") or \
                       key.lower().startswith("assistant"):
                        if isinstance(val, list):
                            atk = teacher_key(val)
                            if atk:
                                teacher_courses.setdefault(atk, set()).add(code)

    # deduplicate per-class subject lists (some codes appear twice in the JSON)
    for lbl in classes_subjects:
        seen, deduped = set(), []
        for code in classes_subjects[lbl]:
            if code not in seen:
                seen.add(code)
                deduped.append(code)
        classes_subjects[lbl] = deduped

    return {
        "classes": list(classes_subjects.keys()),
        "classes_subjects": classes_subjects,
        "all_subjects": all_subjects,
        "teacher_courses": teacher_courses,
        "rooms": rooms,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2.  BUILD & SOLVE  (CP-SAT / ILP)
# ══════════════════════════════════════════════════════════════════════════════

def build_and_solve(data: dict):
    classes          = data["classes"]
    classes_subjects = data["classes_subjects"]
    all_subjects     = data["all_subjects"]
    teacher_courses  = data["teacher_courses"]
    rooms            = data["rooms"]

    subjects = sorted(all_subjects.keys())
    teachers = sorted(teacher_courses.keys())

    NC, NS, NT, NR = len(classes), len(subjects), len(teachers), len(rooms)

    CI = {c: i for i, c in enumerate(classes)}
    SI = {s: i for i, s in enumerate(subjects)}
    TI = {t: i for i, t in enumerate(teachers)}
    RI = {r: i for i, r in enumerate(rooms)}

    # curriculum[c][s] = True iff class c must take subject s
    curriculum = [[False] * NS for _ in range(NC)]
    for cls, codes in classes_subjects.items():
        for code in codes:
            if code in SI:
                curriculum[CI[cls]][SI[code]] = True

    # teaches[t][s] = True iff teacher t teaches subject s
    teaches = [[False] * NS for _ in range(NT)]
    for teacher, codes in teacher_courses.items():
        if teacher in TI:
            for code in codes:
                if code in SI:
                    teaches[TI[teacher]][SI[code]] = True

    # ── model setup ───────────────────────────────────────────────────────────
    model  = cp_model.CpModel()
    solver = cp_model.CpSolver()

    print(f"  Classes  : {NC}")
    print(f"  Subjects : {NS}  (in JSON, some have no teacher → unschedulable)")
    print(f"  Teachers : {NT}")
    print(f"  Rooms    : {NR}")

    # ── Decision variables ────────────────────────────────────────────────────
    # Only create x[c,s,t,r,d,p] when:
    #   • curriculum[c][s] is True          (C5)
    #   • teaches[t][s]    is True          (teacher must know the subject)
    x: dict = {}
    for c, s, t, r, d, p in iprod(
            range(NC), range(NS), range(NT), range(NR),
            range(NUM_DAYS), range(NUM_PERIODS)):
        if not curriculum[c][s]:
            continue
        if not teaches[t][s]:
            continue
        x[c, s, t, r, d, p] = model.new_bool_var(
            f"x_{c}_{s}_{t}_{r}_{d}_{p}")

    print(f"  Variables: {len(x):,}")

    # ── C1: No class double-booked at (d,p) ──────────────────────────────────
    for c, d, p in iprod(range(NC), range(NUM_DAYS), range(NUM_PERIODS)):
        slots = [v for k, v in x.items() if k[0]==c and k[4]==d and k[5]==p]
        if slots:
            model.add(sum(slots) <= 1)

    # ── C2: No room double-booked at (d,p) ───────────────────────────────────
    for r, d, p in iprod(range(NR), range(NUM_DAYS), range(NUM_PERIODS)):
        slots = [v for k, v in x.items() if k[3]==r and k[4]==d and k[5]==p]
        if slots:
            model.add(sum(slots) <= 1)

    # ── C3: No teacher double-booked at (d,p) ────────────────────────────────
    for t, d, p in iprod(range(NT), range(NUM_DAYS), range(NUM_PERIODS)):
        slots = [v for k, v in x.items() if k[2]==t and k[4]==d and k[5]==p]
        if slots:
            model.add(sum(slots) <= 1)

    # ── C4: Each curriculum subject scheduled exactly once per week ───────────
    for c in range(NC):
        for s in range(NS):
            if not curriculum[c][s]:
                continue
            slots = [v for k, v in x.items() if k[0]==c and k[1]==s]
            if slots:
                model.add(sum(slots) == 1)
            # If slots is empty it means no teacher covers (c,s) →
            # the model becomes INFEASIBLE for that pair.
            # The unscheduled-subjects report at the end flags these.

    # ── Objective: maximise before-noon sessions ──────────────────────────────
    obj_terms = []
    for (c, s, t, r, d, p), var in x.items():
        score = W_MAX - PERIOD_WEIGHTS[p]   # P1→12, P2→11, P3→8, P4→5, P5→0
        if score > 0:
            obj_terms.append(score * var)
    model.maximize(sum(obj_terms))

    # ── Solver configuration ──────────────────────────────────────────────────
    solver.parameters.max_time_in_seconds = 120
    solver.parameters.num_search_workers  = 4
    solver.parameters.log_search_progress = False

    print("\nSolving …")
    status = solver.solve(model)

    return solver, status, x, {
        "classes": classes,
        "subjects": subjects,
        "teachers": teachers,
        "rooms": rooms,
        "all_subjects": all_subjects,
        "curriculum": curriculum,
        "classes_subjects": classes_subjects,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3.  OUTPUT  ── timetable grids + summary reports
# ══════════════════════════════════════════════════════════════════════════════

STATUS_MAP = {
    cp_model.OPTIMAL:    "OPTIMAL  ✓",
    cp_model.FEASIBLE:   "FEASIBLE  (time limit reached — solution may not be optimal)",
    cp_model.INFEASIBLE: "INFEASIBLE  ✗",
    cp_model.UNKNOWN:    "UNKNOWN / time limit  ✗",
}

SEP_THIN  = "─" * 114
SEP_THICK = "═" * 114


def print_timetable(solver, status, x, meta):
    print(f"\nSolver status   : {STATUS_MAP.get(status, str(status))}")

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("\n  No timetable could be generated.")
        print("  Likely cause: subjects in L3-S2 / L4 have no teacher in subjects.json.")
        print("  Tip: remove teacherless subjects from the curriculum or add lecturer names.")
        return

    print(f"Objective value : {int(solver.objective_value):,}  "
          "(higher = more sessions scheduled before noon)\n")

    classes      = meta["classes"]
    subjects_idx = meta["subjects"]    # list: index → code
    teachers     = meta["teachers"]
    rooms        = meta["rooms"]
    all_subjects = meta["all_subjects"]

    # ── Collect assignments ───────────────────────────────────────────────────
    # schedule[(class_label, day_idx, period_idx)] = (code, teacher, room)
    schedule: dict = {}
    before_noon = after_noon = 0

    for (c, s, t, r, d, p), var in x.items():
        if solver.value(var) == 1:
            schedule[(classes[c], d, p)] = (
                subjects_idx[s], teachers[t], rooms[r])
            if p < 2:
                before_noon += 1
            else:
                after_noon += 1

    total = before_noon + after_noon
    print(f"Sessions before noon : {before_noon}")
    print(f"Sessions after  noon : {after_noon}")
    if total:
        print(f"Before-noon ratio    : {before_noon/total*100:.1f}%\n")

    # ── Per-class timetable ───────────────────────────────────────────────────
    DAY_SHORT = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    COL = 13

    for cls in classes:
        print(SEP_THICK)
        print(f"  CLASS: {cls}")
        print(SEP_THICK)

        # Grid (codes only)
        print(f"  {'Period':<18}" + "".join(f"{d:<{COL}}" for d in DAY_SHORT))
        print(f"  {SEP_THIN}")
        for p, period_label in enumerate(PERIODS):
            row = f"  {period_label:<18}"
            for d in range(NUM_DAYS):
                entry = schedule.get((cls, d, p))
                cell  = entry[0][:COL-1] if entry else "—"
                row  += f"{cell:<{COL}}"
            print(row)

        # Detailed list
        print(f"\n  {'Day':<11}{'Pd':<5}{'Code':<12}"
              f"{'Subject':<46}{'Teacher':<26}{'Room'}")
        print(f"  {SEP_THIN}")
        for d, day in enumerate(DAYS):
            for p in range(NUM_PERIODS):
                entry = schedule.get((cls, d, p))
                if entry:
                    code, tch, rm = entry
                    name = all_subjects.get(code, {}).get("name", code)
                    name_s = textwrap.shorten(str(name), width=45, placeholder="…")
                    print(f"  {day:<11}{'P'+str(p+1):<5}{code:<12}"
                          f"{name_s:<46}{tch:<26}{rm}")
        print()

    # ── Teacher load summary ──────────────────────────────────────────────────
    t_load: dict[str, list] = {}
    for (cls, d, p), (code, tch, rm) in schedule.items():
        t_load.setdefault(tch, []).append((cls, d, p, code))

    print(SEP_THICK)
    print("  TEACHER LOAD SUMMARY")
    print(SEP_THICK)
    print(f"  {'Teacher':<28}{'#Sessions':>10}  {'Before noon':>12}  Assignments")
    print(f"  {SEP_THIN}")
    for tch in sorted(t_load):
        sessions  = t_load[tch]
        bn        = sum(1 for _, _, p, _ in sessions if p < 2)
        slots_str = "  ".join(
            f"{DAY_SHORT[d]}·P{p+1}({cls})"
            for cls, d, p, _ in sorted(sessions, key=lambda x: (x[1], x[2]))
        )
        print(f"  {tch:<28}{len(sessions):>10}  {bn:>12}  {slots_str}")

    # ── Unscheduled subjects ──────────────────────────────────────────────────
    unscheduled = []
    for cls in classes:
        scheduled_here = {v[0] for k, v in schedule.items() if k[0] == cls}
        for code in meta["classes_subjects"].get(cls, []):
            if code not in scheduled_here:
                unscheduled.append(
                    (cls, code, all_subjects.get(code, {}).get("name", "?")))

    if unscheduled:
        print(f"\n{SEP_THICK}")
        print("  ⚠  UNSCHEDULED SUBJECTS")
        print("     (no teacher assigned in subjects.json, or slot conflict)")
        print(SEP_THICK)
        print(f"  {'Class':<12}{'Code':<14}Subject")
        print(f"  {SEP_THIN}")
        for cls, code, name in unscheduled:
            name_s = textwrap.shorten(str(name), width=60, placeholder="…")
            print(f"  {cls:<12}{code:<14}{name_s}")
    else:
        print(f"\n  ✓  All curriculum subjects successfully scheduled.")


# ══════════════════════════════════════════════════════════════════════════════
# 4.  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    subjects_path = sys.argv[1] if len(sys.argv) > 1 else "subjects.json"
    rooms_path    = sys.argv[2] if len(sys.argv) > 2 else "rooms.json"

    print("=" * 60)
    print("  UYI CS Dept — Timetable Generator (OR-Tools CP-SAT)")
    print("=" * 60)

    print("\n[1/3] Loading data …")
    data = load_data(subjects_path, rooms_path)

    print("\n[2/3] Parsed data summary:")
    print(f"  Classes  : {', '.join(data['classes'])}")
    print(f"  Subjects : {len(data['all_subjects'])} distinct codes")
    print(f"  Teachers : {len(data['teacher_courses'])}")
    print(f"  Rooms    : {len(data['rooms'])}")

    print("\n[3/3] Building and solving CP-SAT model …")
    solver, status, x, meta = build_and_solve(data)

    print_timetable(solver, status, x, meta)