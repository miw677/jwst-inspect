"""w60: the four acceptance rows that were sharing two ids get four ids.

W2-F was the doctor preflight and also the observatory-to-stage rotation. W2-S was the figure and media
publication bar and also the sunshield dimensional finding. Each pair was written at a different time against a
different part of the plan, and the later of each pair never noticed the letter was taken.

The run says so, at step 58 of 65, on an assertion that exists for this. What it could not say is what the
collision had already done quietly: the state matrix maps a technical state to the acceptance rows it feeds,
and three of its states pointed at "W2-S" meaning two different rows between them, so figure_publication and
media_delivery were reported against whichever of the two rows the lookup reached first.

The plan-derived rows keep their letters, because each has a companion — W2-F2 for the attitude leg it does not
cover, W2-S2 for what the scale interval is worth — and the pairing is how they are read. The two
notebook-local rows take free letters: the doctor preflight becomes W2-T and the figure and media bar W2-U.
"""

DOCTOR_OLD = '''{"id": "W2-F", "tier": "evidence_only", "criterion": "doctor preflight green for the render lane",'''
DOCTOR_NEW = '''{"id": "W2-T", "tier": "evidence_only", "criterion": "doctor preflight green for the render lane",'''

FIGURES_OLD = '''{"id": "W2-S", "tier": "release", "criterion": f"every figure in the deliverable is drawn under one declared style,'''
FIGURES_NEW = '''{"id": "W2-U", "tier": "release", "criterion": f"every figure in the deliverable is drawn under one declared style,'''

MAP_OLD = '''"figure_publication": ["W2-S"], "media_delivery": ["W2-S"], "sunshield_geometry": ["W2-S"],'''
MAP_NEW = '''"figure_publication": ["W2-U"], "media_delivery": ["W2-U"], "sunshield_geometry": ["W2-S"],'''

CHECKLIST_OLD = '''- [ ] W2-F Doctor preflight green for the render lane'''
CHECKLIST_NEW = '''- [ ] W2-T Doctor preflight green for the render lane'''

UNIQUE_OLD = '''acceptance row ids must be unique; duplicated:'''
UNIQUE_NEW = '''acceptance row ids must be unique, because the state matrix reaches a row by its id and two rows under one id means one of them is unreachable and the other is reported twice; duplicated:'''


def apply(nbk):
    nbk.sub(DOCTOR_OLD, DOCTOR_NEW)
    nbk.sub(FIGURES_OLD, FIGURES_NEW)
    nbk.sub(MAP_OLD, MAP_NEW)
    nbk.sub(CHECKLIST_OLD, CHECKLIST_NEW)
    nbk.sub(UNIQUE_OLD, UNIQUE_NEW)
